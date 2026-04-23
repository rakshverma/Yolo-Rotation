import os
import cv2
import math
import numpy as np
from ultralytics import YOLO
from infer_combined import BarcodeNNDecoder
from train_detector import rotate_crop_obb


import ipywidgets as widgets
from IPython.display import display, clear_output
from PIL import Image


# ===== CONFIG =====
DETECTOR_WEIGHTS = "/content/Yolo-Rotation/runs/obb/barcode_detector_runs/yolo26s_obb_barcode/weights/best.pt"


CONF_THRESHOLD = 0.5
TOP_K = 3
ZOOM_FACTORS = [0.5, 1.0, 1.15]


IMG_W, IMG_H = 320, 128


print("Loading models...")
yolo = YOLO(DETECTOR_WEIGHTS)   
decoder = BarcodeNNDecoder("best.pth", device="auto")
print("Models loaded")




def draw_obb(image, cx, cy, w, h, angle_rad):
   rect = ((cx, cy), (w, h), math.degrees(angle_rad))
   box = cv2.boxPoints(rect)
   box = np.int32(box)
   cv2.polylines(image, [box], True, (0, 255, 0), 2)
   return image




def decode_image(img):
   results = yolo(img, conf=0.35, verbose=False)


   best_label = None
   best_conf = -1
   best_obb = None


   for det in results:
       if det.obb is None or len(det.obb) == 0:
           continue


       xywhr = det.obb.xywhr.cpu().numpy()
       confs = det.obb.conf.cpu().numpy()


       # Top-K detections
       indices = np.argsort(-confs)[:TOP_K]


       for idx in indices:
           cx, cy, w, h, angle = xywhr[idx]


           for zoom in ZOOM_FACTORS:
               wz = w * zoom
               hz = h * zoom


               crop = rotate_crop_obb(
                   img,
                   cx, cy,
                   wz, hz,
                   math.degrees(angle),
                   out_w=IMG_W,
                   out_h=IMG_H
               )


               if crop is None or crop.size == 0:
                   continue


               decoded = decoder.decode_image(crop)


               if decoded:
                   best = max(decoded, key=lambda x: x.confidence)


                   if best.confidence > best_conf:
                       best_conf = best.confidence
                       best_label = best.data
                       best_obb = (cx, cy, w, h, angle)


   # fallback full image
   if best_conf < CONF_THRESHOLD:
       decoded_full = decoder.decode_image(img)


       if decoded_full:
           best_full = max(decoded_full, key=lambda x: x.confidence)


           if best_full.confidence > best_conf:
               best_conf = best_full.confidence
               best_label = best_full.data
               best_obb = None


   return best_label, best_conf, best_obb




# ===== UI =====
upload = widgets.FileUpload(accept="image/*", multiple=False)
button = widgets.Button(description="Run")
output = widgets.Output()




def get_uploaded_file(upload_widget):
   value = upload_widget.value
   if isinstance(value, (list, tuple)):
       return value[0] if len(value) else None
   elif isinstance(value, dict):
       return list(value.values())[0] if len(value) else None
   return None




def on_click(_):
   with output:
       clear_output()


       file = get_uploaded_file(upload)
       if file is None:
           print("Upload an image first")
           return


       content = file['content']
       img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)


       if img is None:
           print("Invalid image")
           return


       pred, conf, obb = decode_image(img)


       vis = img.copy()


       if obb:
           cx, cy, w, h, angle = obb
           vis = draw_obb(vis, cx, cy, w, h, angle)
       else:
           cv2.putText(vis, "FULL IMG", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1,
                       (255, 255, 0), 2)


       vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


       display(Image.fromarray(vis_rgb))
       print("Prediction:", pred)
       print("Confidence:", round(conf, 3))




button.on_click(on_click)


display(widgets.VBox([upload, button, output]))

