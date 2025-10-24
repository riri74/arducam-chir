import time
import signal
import cv2
import argparse
from RpiCamera import Camera
from Focuser import Focuser
from Autofocus import FocusState, doFocus, laplacian, getROIFrame

exit_ = False
last_sharpness = 0
last_autofocus_time = 0

SHARPNESS_DROP_RATIO = 0.70  # Trigger autofocus if sharpness falls below this % of last best
AUTOFOCUS_COOLDOWN = 3       # Seconds before allowing next autofocus

def sigint_handler(signum, frame):
    global exit_
    exit_ = True

signal.signal(signal.SIGINT, sigint_handler)
signal.signal(signal.SIGTERM, sigint_handler)

def parse_cmdline():
    parser = argparse.ArgumentParser(description='Arducam IMX Autofocus Continuous Mode.')
    parser.add_argument('-i', '--i2c-bus', type=int, required=True,
                        help='Set I2C bus number.')
    parser.add_argument('-v', '--verbose', action="store_true", help='Enable logs.')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_cmdline()
    camera = Camera()
    camera.start_preview(False)

    focuser = Focuser(args.i2c_bus)
    focuser.verbose = args.verbose

    focusState = FocusState()
    focusState.verbose = args.verbose

    print("Starting initial autofocus...")
    doFocus(camera, focuser, focusState)
    last_autofocus_time = time.time()

    frame_count = 0
    start = time.time()

    while not exit_:
        frame = camera.getFrame()
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cv2.imshow("Camera Preview", img)

        # Sharpness measurement
        roi_frame = getROIFrame(focusState.roi, img)
        sharpness = laplacian(roi_frame)

        # Update baseline sharpness when fully focused
        if focusState.isFinish():
            if sharpness > last_sharpness:
                last_sharpness = sharpness

        # Continuous autofocus decision
        if (sharpness < last_sharpness * SHARPNESS_DROP_RATIO and
                time.time() - last_autofocus_time > AUTOFOCUS_COOLDOWN):
            print("Scene lost sharpness. Re-focusing...")
            focusState.reset()
            doFocus(camera, focuser, focusState)
            last_autofocus_time = time.time()

        key = cv2.waitKey(1)
        if key == ord('q'):
            exit_ = True
        if key == ord('f'):
            print("Manual refocus triggered.")
            focusState.reset()
            doFocus(camera, focuser, focusState)
            last_autofocus_time = time.time()

        frame_count += 1
        if time.time() - start >= 1:
            print("{} FPS | Sharpness: {:.2f}".format(frame_count, sharpness))
            start = time.time()
            frame_count = 0

    cv2.imwrite("snapshot.jpg", camera.getFrame())
    print("Image saved: snapshot.jpg")
    camera.close()
    cv2.destroyAllWindows()
