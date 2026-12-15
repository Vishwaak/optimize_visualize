import os, threading, time
import cv2, torch, numpy as np
import torch.nn.functional as F
import pyrealsense2 as rs
from models.pidnet import get_pred_model   # confirm this matches tools/infer.py for L

torch.backends.cudnn.benchmark = True
device = torch.device("cuda")

NUM_CLASSES = 19
MODEL_NAME = "pidnet-l"
WEIGHTS = "pretrained_models/cityscapes/PIDNet_L_Cityscapes_val.pt"  # match your downloaded file
CAM_W, CAM_H, CAM_FPS = 640, 480, 30   # RealSense color stream
INPUT_W, INPUT_H = 768, 384            # model input (Cityscapes 2:1 aspect); raise if FPS allows
SHOW_WINDOW = True

MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

PALETTE = torch.tensor([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153],
    [153, 153, 153], [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152],
    [70, 130, 180], [220, 20, 60], [255, 0, 0], [0, 0, 142], [0, 0, 70],
    [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32]], dtype=torch.uint8, device=device)


def load_model():
    model = get_pred_model(MODEL_NAME, NUM_CLASSES)
    state = torch.load(WEIGHTS, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("missing keys:", missing, flush=True)
    print("unexpected keys:", unexpected, flush=True)   # both should be empty
    return model.to(device).eval().half()


class RealSenseCamera:
    """Reads color frames from a RealSense on a background thread."""
    def __init__(self, width=CAM_W, height=CAM_H, fps=CAM_FPS):
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        try:
            self.pipeline.start(config)
        except RuntimeError as e:
            raise RuntimeError(
                f"RealSense failed to start: {e}. Check the USB connection "
                "and that no other process is using the camera.")
        self.frame = None
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=1000)
            except RuntimeError:
                continue   # timeout; try again
            color = frames.get_color_frame()
            if color:
                self.frame = np.asanyarray(color.get_data()).copy()   # copy so the buffer can be reused

    def read(self):
        return self.frame

    def stop(self):
        self.running = False
        self.thread.join(timeout=2)
        self.pipeline.stop()


@torch.inference_mode()
def segment(model, frame):
    h, w = frame.shape[:2]

    x = torch.from_numpy(frame).to(device, non_blocking=True)
    x = x.flip(-1).permute(2, 0, 1).unsqueeze(0).float() / 255.0   # BGR -> RGB, normalize
    x = F.interpolate(x, size=(INPUT_H, INPUT_W), mode="bilinear", align_corners=False)
    x = ((x - MEAN) / STD).half()

    logits = model(x)
    logits = F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
    pred = logits.argmax(1)[0]
    color = PALETTE[pred]
    return color.cpu().numpy()[:, :, ::-1]   # RGB -> BGR for OpenCV


def main():
    print("Loading model...", flush=True)
    model = load_model()

    print("Starting RealSense...", flush=True)
    cam = RealSenseCamera()

    waited = 0.0
    while cam.read() is None:
        time.sleep(0.05)
        waited += 0.05
        if waited > 10:
            raise RuntimeError("RealSense started but returned no color frames after 10s.")
    print(f"First frame received: {cam.read().shape}", flush=True)

    dummy = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
    for _ in range(3):
        segment(model, dummy)
    torch.cuda.synchronize()
    print("Warm-up done. Running.", flush=True)

    use_window = SHOW_WINDOW and bool(os.environ.get("DISPLAY"))
    if SHOW_WINDOW and not use_window:
        print("No DISPLAY found; saving frames to latest.png instead.", flush=True)

    frames, t0 = 0, time.time()
    try:
        while True:
            frame = cam.read()
            color = np.ascontiguousarray(segment(model, frame))
            overlay = cv2.addWeighted(frame, 0.5, color, 0.5, 0)
            frames += 1

            if use_window:
                cv2.imshow("PIDNet-L + RealSense", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                cv2.imwrite("latest.png", overlay)

            if frames % 30 == 0:
                fps = frames / (time.time() - t0)
                print(f"frames={frames} FPS={fps:.1f}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()