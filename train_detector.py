import os, sys, argparse, math
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_generator import build_yolo_dataset, generate_yolo_scene, YOLO_CLASS_MAP

BARCODE_TYPES    = ['EAN13', 'UPCA', 'CODE128']
DEFAULT_DATA_DIR = 'yolo_obb_dataset'
DEFAULT_MODEL    = 'yolo26s-obb.pt'         
DEFAULT_YAML     = 'yolo26s-obb.yaml'       
DEFAULT_WEIGHTS  = 'barcode_detector_obb.pt' 

def rotate_crop_obb(image_bgr: np.ndarray,
                    cx: float, cy: float,
                    w: float, h: float,
                    angle_deg: float,
                    out_w: int = 320,
                    out_h: int = 128,
                    pad: int = 8) -> np.ndarray:
    ih, iw = image_bgr.shape[:2]

    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    M[0, 2] += iw / 2 - cx
    M[1, 2] += ih / 2 - cy
    new_cx, new_cy = iw / 2, ih / 2

    rotated = cv2.warpAffine(image_bgr, M, (iw, ih),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)

    crop_w = int(w) + 2 * pad
    crop_h = int(h) + 2 * pad
    x1 = max(0, int(new_cx - crop_w / 2))
    y1 = max(0, int(new_cy - crop_h / 2))
    x2 = min(iw, x1 + crop_w)
    y2 = min(ih, y1 + crop_h)
    crop = rotated[y1:y2, x1:x2]

    if crop.size == 0:
        crop = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        return crop

    if crop.shape[0] > crop.shape[1]:          # height > width → transpose
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)

    crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return crop



def xywhr_to_obb_label(cls_idx: int,
                        cx_n: float, cy_n: float,
                        w_n: float, h_n: float,
                        angle_deg: float) -> str:
    cos_a = math.cos(math.radians(angle_deg))
    sin_a = math.sin(math.radians(angle_deg))
    hw, hh = w_n / 2, h_n / 2

    corners = np.array([[-hw, -hh],
                         [ hw, -hh],
                         [ hw,  hh],
                         [-hw,  hh]])

    R = np.array([[cos_a, -sin_a],
                  [sin_a,  cos_a]])

    rotated = (R @ corners.T).T
    rotated[:, 0] += cx_n
    rotated[:, 1] += cy_n

    rotated = np.clip(rotated, 0.0, 1.0)

    pts = " ".join(f"{x:.6f} {y:.6f}" for x, y in rotated)
    return f"{cls_idx} {pts}\n"



def generate_dataset(output_dir=DEFAULT_DATA_DIR, n_train=8000, n_val=800,
                     img_size=640, difficulty=0.4):
    print(f"\n{'='*60}")
    print(f"  Generating YOLO-OBB detector dataset")
    print(f"  Train: {n_train}  Val: {n_val}  ImgSize: {img_size}")
    print(f"  Rotation range: ±90°  (full coverage)")
    print(f"{'='*60}\n")

    build_yolo_dataset(
        output_dir = output_dir,
        n_train    = n_train,
        n_val      = n_val,
        img_size   = img_size,
        difficulty = difficulty,
        obb        = True,   
        max_angle  = 90,     
    )

def train_detector(data_dir=DEFAULT_DATA_DIR,
                   base_model=DEFAULT_MODEL,
                   base_yaml=DEFAULT_YAML,
                   output_weights=DEFAULT_WEIGHTS,
                   epochs=50, img_size=640, batch=16, device=''):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    yaml_path = os.path.join(data_dir, 'dataset.yaml')
    if not os.path.exists(yaml_path):
        print(f"ERROR: {yaml_path} not found. Run with --generate first.")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Training YOLO26n-OBB barcode detector")
    print(f"  Architecture: {base_yaml}")
    print(f"  Weights:      {base_model}")
    print(f"  Dataset:      {yaml_path}")
    print(f"  Epochs:       {epochs}")
    print(f"  Rotation aug: ±90° (degrees=90)")
    print(f"{'='*60}\n")

    if not os.path.exists(base_model):
        raise FileNotFoundError(f"Missing weights: {base_model}")

    model = YOLO(base_model)

    results = model.train(
        data      = yaml_path,
        epochs    = epochs,
        imgsz     = img_size,
        batch     = batch,
        device    = device if device else ('0' if _gpu_available() else 'cpu'),
        project   = 'barcode_detector_runs',
        name      = 'yolo26s_obb_barcode',
        exist_ok  = True,
        degrees    = 90,       
        translate  = 0.05,
        scale      = 0.4,
        shear      = 1.0,      
        perspective= 0.0003,   
        flipud     = 0.2,      
        fliplr     = 0.5,      
        mosaic     = 0.8,
        mixup      = 0.0,
        hsv_h      = 0.01,
        hsv_s      = 0.3,
        hsv_v      = 0.3,

        lr0           = 1e-3,
        lrf           = 0.01,
        warmup_epochs = 3,

        conf      = 0.25,
        iou       = 0.45,

        save      = True,
        plots     = True,
    )

    best_weights = os.path.join('barcode_detector_runs',
                                'yolo26s_obb_barcode', 'weights', 'best.pt')
    if os.path.exists(best_weights):
        import shutil
        shutil.copy(best_weights, output_weights)
        print(f"\n✓ Best OBB weights saved → {output_weights}")
    else:
        print(f"\nWarning: best.pt not found at {best_weights}")

    return results



def export_detector(weights=DEFAULT_WEIGHTS, fmt='onnx', img_size=640):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed.")
        sys.exit(1)

    if not os.path.exists(weights):
        print(f"ERROR: {weights} not found. Train first.")
        sys.exit(1)

    model = YOLO(weights)
    path  = model.export(format=fmt, imgsz=img_size, simplify=True, opset=17)
    print(f"✓ Exported OBB model → {path}")
    return path



class TwoStageBarcodeScanner:

    def __init__(self, detector_weights=DEFAULT_WEIGHTS,
                 decoder_checkpoint='barcode_best.pth',
                 decoder_img_h=128, decoder_img_w=320,
                 det_conf=0.35, device=None):
        try:
            from ultralytics import YOLO as _YOLO
        except ImportError:
            raise ImportError("pip install ultralytics")

        import torch
        from model import BarcodeDecoder, BARCODE_TYPES

        self.device    = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.img_h     = decoder_img_h
        self.img_w     = decoder_img_w
        self.det_conf  = det_conf

        # Stage 1 — OBB detector
        self.detector  = _YOLO(detector_weights)

        # Stage 2 — decoder
        self.decoder = BarcodeDecoder(img_h=decoder_img_h,
                                      use_detection=False).to(self.device)
        if os.path.exists(decoder_checkpoint):
            ckpt = torch.load(decoder_checkpoint, map_location=self.device)
            self.decoder.load_state_dict(ckpt['model_state'])
            print(f"Decoder loaded: {decoder_checkpoint}  "
                  f"val_acc={ckpt.get('val_acc','?')}")
        else:
            print(f"Warning: decoder checkpoint {decoder_checkpoint} not found")
        self.decoder.eval()

    def scan(self, image_bgr: np.ndarray) -> list:
        import torch

        results_det = self.detector(image_bgr, conf=self.det_conf, verbose=False)
        ih, iw = image_bgr.shape[:2]
        output = []

        for det in results_det:
            if det.obb is None or len(det.obb) == 0:
                continue

            xywhr = det.obb.xywhr.cpu().numpy()
            confs  = det.obb.conf.cpu().numpy()
            clss   = det.obb.cls.cpu().numpy().astype(int)

            for (cx, cy, bw, bh, angle_rad), conf, cls_idx in \
                    zip(xywhr, confs, clss):

                angle_deg = math.degrees(float(angle_rad))

                # ── Deskew crop using OBB angle ───────────────────────────
                crop_bgr = rotate_crop_obb(
                    image_bgr, cx, cy, bw, bh, angle_deg,
                    out_w=self.img_w, out_h=self.img_h, pad=8)

                gray    = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
                tensor  = (torch.from_numpy(gray).float()
                           .unsqueeze(0).unsqueeze(0) / 255.0).to(self.device)

                with torch.no_grad():
                    decoded, type_preds, _ = self.decoder.decode(tensor)

                output.append({
                    'barcode':   decoded[0] if decoded else '',
                    'type':      (type_preds[0] if type_preds
                                  else BARCODE_TYPES[cls_idx]),
                    'obb_xywhr': [float(cx), float(cy),
                                  float(bw), float(bh), float(angle_rad)],
                    'angle_deg': round(angle_deg, 2),
                    'conf':      float(conf),
                })

        return output

    def scan_file(self, image_path: str) -> list:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read {image_path}")
        return self.scan(img)


def _gpu_available():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# ── Quick test ────────────────────────────────────────────────────────────────

def test_pipeline(detector_weights=DEFAULT_WEIGHTS,
                  decoder_checkpoint='barcode_best.pth', n=5):
    """Generate n rotated synthetic scenes and run the full OBB pipeline."""
    from dataset_generator import generate_yolo_scene

    print(f"\n{'='*60}")
    print(f"  Two-stage OBB pipeline test  ({n} samples)")
    print(f"{'='*60}\n")

    scanner = TwoStageBarcodeScanner(
        detector_weights   = detector_weights,
        decoder_checkpoint = decoder_checkpoint)

    correct = 0
    for i in range(n):
        # Generate scenes with heavy rotation to stress-test deskewing
        img, label_str = generate_yolo_scene(
            num_barcodes=1, difficulty=0.3,
            obb=True, max_angle=90)

        results = scanner.scan(img)

        gt_class = int(label_str.strip().split()[0]) if label_str.strip() else -1
        gt_type  = BARCODE_TYPES[gt_class] if 0 <= gt_class < 3 else '?'

        if results:
            r = results[0]
            hit = (r['type'] == gt_type)
            correct += hit
            status = '✓' if hit else '✗'
            print(f"  [{i+1}] {status}  pred={r['barcode']}  "
                  f"type={r['type']}  gt={gt_type}  "
                  f"angle={r['angle_deg']:+.1f}°  conf={r['conf']:.2f}")
        else:
            print(f"  [{i+1}] ✗  No detection  gt_type={gt_type}")

    print(f"\nType accuracy: {correct}/{n} = {correct/n:.1%}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLO26s-OBB barcode detector')

    parser.add_argument('--generate',  action='store_true', help='Generate OBB dataset')
    parser.add_argument('--train',     action='store_true', help='Train OBB detector')
    parser.add_argument('--export',    action='store_true', help='Export to ONNX')
    parser.add_argument('--test',      action='store_true', help='Test two-stage pipeline')
    parser.add_argument('--all',       action='store_true',
                        help='Generate + train + export + test')

    parser.add_argument('--n_train',   type=int,   default=8000)
    parser.add_argument('--n_val',     type=int,   default=800)
    parser.add_argument('--epochs',    type=int,   default=50)
    parser.add_argument('--batch',     type=int,   default=16)
    parser.add_argument('--imgsz',     type=int,   default=640)
    parser.add_argument('--data_dir',  type=str,   default=DEFAULT_DATA_DIR)
    parser.add_argument('--model',     type=str,   default=DEFAULT_MODEL)
    parser.add_argument('--yaml',      type=str,   default=DEFAULT_YAML)
    parser.add_argument('--weights',   type=str,   default=DEFAULT_WEIGHTS)
    parser.add_argument('--decoder',   type=str,   default='barcode_best.pth')
    parser.add_argument('--device',    type=str,   default='')
    parser.add_argument('--difficulty',type=float, default=0.4)
    args = parser.parse_args()

    do_gen    = args.generate or args.all
    do_train  = args.train    or args.all
    do_export = args.export   or args.all
    do_test   = args.test     or args.all

    if do_gen:
        generate_dataset(output_dir=args.data_dir, n_train=args.n_train,
                         n_val=args.n_val, img_size=args.imgsz,
                         difficulty=args.difficulty)

    if do_train:
        train_detector(data_dir=args.data_dir,
                       base_model=args.model, base_yaml=args.yaml,
                       output_weights=args.weights, epochs=args.epochs,
                       img_size=args.imgsz, batch=args.batch, device=args.device)

    if do_export:
        export_detector(weights=args.weights, fmt='onnx', img_size=args.imgsz)

    if do_test:
        test_pipeline(detector_weights=args.weights,
                      decoder_checkpoint=args.decoder)

    if not any([do_gen, do_train, do_export, do_test]):
        parser.print_help()
        print("\nExamples:")
        print("  python train_detector.py --all")
        print("  python train_detector.py --generate --n_train 8000")
        print("  python train_detector.py --train --epochs 50")
        print("  python train_detector.py --test")