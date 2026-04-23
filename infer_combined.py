import os
import numpy as np
import cv2
import torch
from typing import List, Optional, Tuple
from dataclasses import dataclass, field

from model_combined import (BarcodeDecoder, BARCODE_TYPES, CHARS,
                   beam_search_ctc, greedy_ctc_decode,
                   ean13_checksum_correct, ean13_checksum_valid)

@dataclass
class BarcodeResult:
    data:       str
    bartype:    str
    confidence: float
    bbox:       Optional[Tuple[int,int,int,int]] = None   # x, y, w, h


# ─── Preprocessing ────────────────────────────────────────────────────────────

def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _morph_heal(img: np.ndarray) -> np.ndarray:
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    healed   = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel_v)
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
    healed   = cv2.morphologyEx(healed, cv2.MORPH_OPEN, kernel_h)
    return healed


def _enhance(img: np.ndarray, heal_creases: bool = True) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img   = clahe.apply(img)
    if heal_creases:
        img = _morph_heal(img)
    return img


def preprocess(img: np.ndarray, img_h: int = 128, img_w: int = 256,
               enhance: bool = True) -> torch.Tensor:
    img    = _to_gray(img)
    if enhance:
        img = _enhance(img)
    img    = cv2.resize(img, (img_w, img_h))
    return torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0) / 255.0


def preprocess_multi(img: np.ndarray,
                      img_h: int = 128, img_w: int = 256) -> torch.Tensor:
    gray     = _to_gray(img)
    variants = []

    v0 = _enhance(gray.copy(), heal_creases=True)
    variants.append(cv2.resize(v0, (img_w, img_h)))

    _, v1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(cv2.resize(v1, (img_w, img_h)))

    v2 = _enhance(cv2.bitwise_not(gray), heal_creases=True)
    variants.append(cv2.resize(v2, (img_w, img_h)))

    v3 = _enhance(gray.copy(), heal_creases=False)
    variants.append(cv2.resize(v3, (img_w, img_h)))

    return torch.stack(
        [torch.from_numpy(v).float().unsqueeze(0) / 255.0 for v in variants], 0
    )  


def preprocess_batch(imgs: List[np.ndarray],
                      img_h: int = 128, img_w: int = 256) -> torch.Tensor:
    tensors = [preprocess(img, img_h, img_w).squeeze(0) for img in imgs]
    return torch.stack(tensors, 0)


def ctc_decode_with_conf(log_probs: torch.Tensor,
                          use_beam: bool = True,
                          beam_width: int = 10) -> Tuple[List[str], List[float]]:

    if use_beam:
        preds = beam_search_ctc(log_probs, beam_width=beam_width)
    else:
        preds = greedy_ctc_decode(log_probs)

    T, B, V = log_probs.shape
    blank   = V - 1
    probs   = log_probs.exp()
    confs   = []
    for b in range(B):
        seq  = probs[:, b, :].argmax(dim=1).tolist()
        bprob = probs[:, b, :].max(dim=1).values.tolist()
        prev  = -1
        char_confs = []
        for idx, p in zip(seq, bprob):
            if idx != blank and idx != prev:
                char_confs.append(p)
            prev = idx
        confs.append(float(np.mean(char_confs)) if char_confs else 0.0)

    return preds, confs

class BarcodeNNDecoder:


    def __init__(self, checkpoint_path: str = 'barcode_best.pth',
                 img_h: int = 128, img_w: int = 256,
                 device: str = 'auto',
                 use_beam: bool = True, beam_width: int = 10):
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.img_h      = img_h
        self.img_w      = img_w
        self.use_beam   = use_beam
        self.beam_width = beam_width

        self.model = BarcodeDecoder(img_h=img_h).to(self.device)

        if os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(ckpt['model_state'])
            print(f"Loaded: {checkpoint_path}  "
                  f"(val_acc={ckpt.get('val_acc', '?'):.4f})")
        else:
            print(f"Warning: checkpoint '{checkpoint_path}' not found — "
                  f"using random weights. Run train.py first.")

        self.model.eval()

    @torch.no_grad()
    def decode_batch(self, imgs: List[np.ndarray],
                      apply_checksum: bool = True) -> List[BarcodeResult]:
        batch   = preprocess_batch(imgs, self.img_h, self.img_w).to(self.device)
        outputs = self.model(batch)

        preds, confs = ctc_decode_with_conf(
            outputs['ctc_logits'],
            use_beam   = self.use_beam,
            beam_width = self.beam_width,
        )

        if apply_checksum:
            preds = [ean13_checksum_correct(p) for p in preds]

        type_probs = torch.softmax(outputs['type_logits'], dim=1)
        type_confs = type_probs.max(dim=1).values.cpu().tolist()

        results = []
        for data, conf, tconf in zip(preds, confs, type_confs):
            # Bonus confidence if checksum validates
            checksum_bonus = 0.05 if ean13_checksum_valid(data) else 0.0
            combined_conf  = round(0.7*conf + 0.3*tconf + checksum_bonus, 4)
            results.append(BarcodeResult(
                data       = data,
                bartype    = 'EAN13',
                confidence = min(1.0, combined_conf),
            ))
        return results

    @torch.no_grad()
    def decode_image(self, img: np.ndarray,
                      use_sliding_window: bool = True,
                      use_multiscale: bool = True,
                      use_multiview: bool = True,
                      min_confidence: float = 0.3) -> List[BarcodeResult]:
        candidates = []

        r = self.decode_batch([img])[0]
        if r.data and r.confidence >= min_confidence:
            h, w   = img.shape[:2]
            r.bbox = (0, 0, w, h)
            candidates.append(r)

        # 2. Multi-view preprocessing (handles creases, dark labels, etc.)
        if use_multiview:
            views = preprocess_multi(img, self.img_h, self.img_w).to(self.device)
            # views: (4, 1, H, W) — decode all 4 in one batch
            outputs = self.model(views)
            preds, confs = ctc_decode_with_conf(
                outputs['ctc_logits'], use_beam=self.use_beam,
                beam_width=self.beam_width,
            )
            preds = [ean13_checksum_correct(p) for p in preds]
            h, w  = img.shape[:2]
            for pred, conf in zip(preds, confs):
                if pred and conf >= min_confidence:
                    cs_bonus = 0.05 if ean13_checksum_valid(pred) else 0.0
                    candidates.append(BarcodeResult(
                        data       = pred,
                        bartype    = 'EAN13',
                        confidence = min(1.0, round(conf + cs_bonus, 4)),
                        bbox       = (0, 0, w, h),
                    ))

        # 3. Multi-scale
        if use_multiscale:
            h, w = img.shape[:2]
            for scale in [0.5, 0.75, 1.5]:
                scaled = cv2.resize(img, (int(w*scale), int(h*scale)))
                r      = self.decode_batch([scaled])[0]
                if r.data and r.confidence >= min_confidence:
                    r.bbox = (0, 0, w, h)
                    candidates.append(r)

        # 4. Horizontal strips (barcode may be in a band)
        if use_sliding_window:
            h, w = img.shape[:2]
            for strip, sy, sh in self._horizontal_strips(img):
                r = self.decode_batch([strip])[0]
                if r.data and r.confidence >= min_confidence:
                    r.bbox = (0, sy, w, sh)
                    candidates.append(r)
            for strip, sx, sw in self._vertical_strips(img):
                r = self.decode_batch([strip])[0]
                if r.data and r.confidence >= min_confidence:
                    r.bbox = (sx, 0, sw, h)
                    candidates.append(r)

        return self._deduplicate(candidates)

    # ── strip helpers ─────────────────────────────────────────────────────────

    def _horizontal_strips(self, img: np.ndarray, num_strips: int = 4,
                             overlap: float = 0.3):
        h, w = img.shape[:2]
        step = h // num_strips
        for i in range(num_strips):
            y0 = max(0, i*step - int(step*overlap))
            y1 = min(h, (i+1)*step + int(step*overlap))
            s  = img[y0:y1, :]
            if s.shape[0] > 10:
                yield s, y0, y1-y0

    def _vertical_strips(self, img: np.ndarray, num_strips: int = 3,
                          overlap: float = 0.25):
        h, w = img.shape[:2]
        step = w // num_strips
        for i in range(num_strips):
            x0 = max(0, i*step - int(step*overlap))
            x1 = min(w, (i+1)*step + int(step*overlap))
            s  = img[:, x0:x1]
            if s.shape[1] > 10:
                yield s, x0, x1-x0

    def _deduplicate(self, results: List[BarcodeResult],
                      max_results: int = 10) -> List[BarcodeResult]:
        seen = {}
        for r in results:
            if r.data:
                key = r.data.strip()
                if key not in seen or r.confidence > seen[key].confidence:
                    seen[key] = r
        return sorted(seen.values(), key=lambda x: -x.confidence)[:max_results]


# ─── ZBar comparison ──────────────────────────────────────────────────────────

class ZBarComparator:

    def __init__(self, nn_decoder: BarcodeNNDecoder):
        self.nn      = nn_decoder
        self.zbar_ok = self._check_zbar()

    def _check_zbar(self) -> bool:
        try:
            from pyzbar import pyzbar
            return True
        except ImportError:
            print("pyzbar not installed — ZBar comparison unavailable.")
            return False

    def decode_with_zbar(self, img: np.ndarray) -> List[BarcodeResult]:
        if not self.zbar_ok:
            return []
        from pyzbar import pyzbar
        gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        decoded = pyzbar.decode(gray)
        results = []
        for d in decoded:
            data  = d.data.decode('utf-8', errors='replace')
            rect  = d.rect
            results.append(BarcodeResult(
                data       = data,
                bartype    = d.type,
                confidence = 1.0,
                bbox       = (rect.left, rect.top, rect.width, rect.height),
            ))
        return results

    def compare(self, img: np.ndarray) -> dict:
        nn_res   = self.nn.decode_image(img)
        zbar_res = self.decode_with_zbar(img)
        zbar_set = {r.data.strip() for r in zbar_res}
        nn_set   = {r.data.strip() for r in nn_res}
        in_both  = zbar_set & nn_set
        return {
            'nn_results':     nn_res,
            'zbar_results':   zbar_res,
            'match':          len(in_both),
            'only_zbar':      list(zbar_set - nn_set),
            'only_nn':        list(nn_set   - zbar_set),
            'agreement_rate': len(in_both) / max(1, len(zbar_set | nn_set)),
        }


# ─── CLI ──────────────────────────────────────────────────────────────────────

def decode_file(path: str, checkpoint: str = 'barcode_best.pth',
                compare_zbar: bool = False):
    img = cv2.imread(path)
    if img is None:
        print(f"Could not read: {path}")
        return

    decoder = BarcodeNNDecoder(checkpoint_path=checkpoint,
                                use_beam=True, beam_width=10)
    results = decoder.decode_image(img)

    print(f"\nNN Results for: {path}")
    if not results:
        print("  No barcodes detected.")
    for r in results:
        cs = "✓" if ean13_checksum_valid(r.data) else "✗"
        print(f" '{r.data}'  conf={r.confidence:.3f}  bbox={r.bbox}")

    if compare_zbar:
        comp = ZBarComparator(decoder)
        cmp  = comp.compare(img)
        print(f"\nZBar Results:")
        for r in cmp['zbar_results']:
            print(f"  [{r.bartype}] '{r.data}'")
        print(f"Agreement: {cmp['agreement_rate']:.2%}")
        if cmp['only_zbar']:
            print(f"Only ZBar: {cmp['only_zbar']}")
        if cmp['only_nn']:
            print(f"Only NN:   {cmp['only_nn']}")


if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path:
        compare = '--compare' in sys.argv
        decode_file(path, compare_zbar=compare)
    else:
        print("Usage: python inference.py <image_path> [--compare]")