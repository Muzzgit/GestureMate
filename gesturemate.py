import cv2
import mediapipe as mp
import pyautogui
import math
from enum import IntEnum
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
from google.protobuf.json_format import MessageToDict
import screen_brightness_control as sbcontrol

pyautogui.FAILSAFE = False
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Gesture Encodings
class Gest(IntEnum):
    # Binary Encoded
    """
    Enum for mapping all hand gesture to binary number.
    """
    FIST = 0
    PINKY = 1
    RING = 2
    MID = 4
    LAST3 = 7
    INDEX = 8
    FIRST2 = 12
    LAST4 = 15
    THUMB = 16
    PALM = 31
    # Gesture Mappings
    V_GEST = 33
    TWO_FINGER_CLOSED = 34
    PINCH_MAJOR = 35
    PINCH_MINOR = 36

# Multi-handedness Labels
class HLabel(IntEnum):
    MINOR = 0
    MAJOR = 1

# Convert Mediapipe Landmarks to recognizable Gestures
class HandRecog:
    """
    Convert Mediapipe Landmarks to recognizable Gestures.
    """

    def __init__(self, hand_label):
        """
        Constructs all the necessary attributes for the HandRecog object.

        Parameters
        ----------
            finger : int
                Represent gesture corresponding to Enum 'Gest',
                stores computed gesture for current frame.
            ori_gesture : int
                Represent gesture corresponding to Enum 'Gest',
                stores gesture being used.
            prev_gesture : int
                Represent gesture corresponding to Enum 'Gest',
                stores gesture computed for previous frame.
            frame_count : int
                total no. of frames since 'ori_gesture' is updated.
            hand_result : Object
                Landmarks obtained from mediapipe.
            hand_label : int
                Represents multi-handedness corresponding to Enum 'HLabel'.
        """
        self.finger = 0
        self.ori_gesture = Gest.PALM
        self.prev_gesture = Gest.PALM
        self.frame_count = 0
        self.hand_result = None
        self.hand_label = hand_label

    def update_hand_result(self, hand_result):
        self.hand_result = hand_result

    def get_signed_dist(self, point):
        """
        returns signed euclidean distance between 'point'.

        Parameters
        ----------
        point : list contaning two elements of type list/tuple which represents
            landmark point.

        Returns
        -------
        float
        """
        sign = -1
        if self.hand_result.landmark[point[0]].y < self.hand_result.landmark[point[1]].y:
            sign = 1
        dist = (self.hand_result.landmark[point[0]].x - self.hand_result.landmark[point[1]].x) ** 2
        dist += (self.hand_result.landmark[point[0]].y - self.hand_result.landmark[point[1]].y) ** 2
        dist = math.sqrt(dist)
        return dist * sign

    def get_dist(self, point):
        """
        returns euclidean distance between 'point'.

        Parameters
        ----------
        point : list contaning two elements of type list/tuple which represents
            landmark point.

        Returns
        -------
        float
        """
        dist = (self.hand_result.landmark[point[0]].x - self.hand_result.landmark[point[1]].x) ** 2
        dist += (self.hand_result.landmark[point[0]].y - self.hand_result.landmark[point[1]].y) ** 2
        dist = math.sqrt(dist)
        return dist

    def get_dz(self, point):
        """
        returns absolute difference on z-axis between 'point'.

        Parameters
        ----------
        point : list contaning two elements of type list/tuple which represents
            landmark point.

        Returns
        -------
        float
        """
        return abs(self.hand_result.landmark[point[0]].z - self.hand_result.landmark[point[1]].z)

    # Function to find Gesture Encoding using current finger_state.
    # Finger_state: 1 if finger is open, else 0
    def set_finger_state(self):
        """
        set 'finger' by computing ratio of distance between finger tip
        , middle knuckle, base knuckle.

        Returns
        -------
        None
        """
        if self.hand_result == None:
            return

        points = [[8, 5, 0], [12, 9, 0], [16, 13, 0], [20, 17, 0]]
        self.finger = 0
        self.finger = self.finger | 0  # thumb
        for idx, point in enumerate(points):
            dist = self.get_signed_dist(point[:2])
            dist2 = self.get_signed_dist(point[1:])
            try:
                ratio = round(dist / dist2, 1)
            except:
                ratio = round(dist1 / 0.01, 1)
            self.finger = self.finger << 1
            if ratio > 0.5:
                self.finger = self.finger | 1

    # Handling Fluctations due to noise
    def get_gesture(self):
        """
        returns int representing gesture corresponding to Enum 'Gest'.
        sets 'frame_count', 'ori_gesture', 'prev_gesture',
        handles fluctations due to noise.

        Returns
        -------
        int
        """
        if self.hand_result == None:
            return Gest.PALM

        current_gesture = Gest.PALM
        if self.finger in [Gest.LAST3, Gest.LAST4] and self.get_dist([8, 4]) < 0.05:
            if self.hand_label == HLabel.MINOR:
                current_gesture = Gest.PINCH_MINOR
            else:
                current_gesture = Gest.PINCH_MAJOR

        elif Gest.FIRST2 == self.finger:
            point = [[8, 12], [5, 9]]
            dist1 = self.get_dist(point[0])
            dist2 = self.get_dist(point[1])
            ratio = dist1 / dist2
            if ratio > 1.7:
                current_gesture = Gest.V_GEST
            else:
                if self.get_dz([8, 12]) < 0.1:
                    current_gesture = Gest.TWO_FINGER_CLOSED
                else:
                    current_gesture = Gest.MID
        else:
            current_gesture = self.finger

        if current_gesture == self.prev_gesture:
            self.frame_count += 1
        else:
            self.frame_count = 0

        self.prev_gesture = current_gesture

        if self.frame_count > 4:
            self.ori_gesture = current_gesture
        return self.ori_gesture

# Executes commands according to detected gestures
class Controller:
    """
    Executes commands according to detected gestures.

    Attributes
    ----------
    tx_old : int
        previous mouse location x coordinate
    ty_old : int
        previous mouse location y coordinate
    flag : bool
        true if V gesture is detected
    grabflag : bool
        true if FIST gesture is detected
    pinchmajorflag : bool
        true if PINCH gesture is detected through MAJOR hand,
        on x-axis 'Controller.changesystembrightness',
        on y-axis 'Controller.changesystemvolume'.
    pinchminorflag : bool
        true if PINCH gesture is detected through MINOR hand,
        on x-axis 'Controller.scrollHorizontal',
        on y-axis 'Controller.scrollVertical'.
    pinchstartxcoord : int
        x coordinate of hand landmark when pinch gesture is started.
    pinchstartycoord : int
        y coordinate of hand landmark when pinch gesture is started.
    pinchdirectionflag : bool
        true if pinch gesture movment is along x-axis,
        otherwise false
    prevpinchlv : int
        stores quantized magnitued of prev pinch gesture displacment, from
        starting position
    pinchlv : int
        stores quantized magnitued of pinch gesture displacment, from
        starting position
    framecount : int
        stores no. of frames since 'pinchlv' is updated.
    prev_hand : tuple
        stores (x, y) coordinates of hand in previous frame.
    pinch_threshold : float
        step size for quantization of 'pinchlv'.
    """

    tx_old = 0
    ty_old = 0
    trial = True
    flag = False
    grabflag = False
    pinchmajorflag = False
    pinchminorflag = False
    pinchstartxcoord = None
    pinchstartycoord = None
    pinchdirectionflag = None
    prevpinchlv = 0
    pinchlv = 0
    framecount = 0
    prev_hand = None
    pinch_threshold = 0.3

    def changesystemvolume(self):
        """
        Control system volume according to vertical displacment of hand.

        Returns
        -------
        None
        """
        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = cast(interface, POINTER(IAudioEndpointVolume))
        volRange = volume.GetVolumeRange()
        volume.SetMasterVolumeLevel(Controller.pinchlv * (volRange[1] - volRange[0]) + volRange[0], None)

    def changesystembrightness(self):
        """
        Control system display brightness according to horizontal displacment
        of hand.

        Returns
        -------
        None
        """
        sbcontrol.set_brightness(Controller.pinchlv * 100)

    def scrollVertical(self):
        """
        Scroll vertically according to vertical displacment of hand.

        Returns
        -------
        None
        """
        pyautogui.scroll(120 if Controller.pinchlv > 0 else -120)

    def scrollHorizontal(self):
        """
        Scroll horizontally according to horizontal displacment of hand.

        Returns
        -------
        None
        """
        pyautogui.hscroll(-120 if Controller.pinchlv > 0 else 120)

    def key_press(key):
        """Simulates a keyboard key press."""
        pyautogui.keyDown(key)

    def key_release(key):
        """Simulates a keyboard key release."""
        pyautogui.keyUp(key)

    def get_position(hand_result):
        """
        Get (x, y) pixel coordinates of index finger from hand landmarks.

        Parameters
        ----------
        hand_result : Object
            Landmarks obtained from mediapipe.

        Returns
        -------
        tuple
        """
        x, y = None, None
        img_w, img_h = pyautogui.size()
        if hand_result:
            x = hand_result.landmark[8].x * img_w
            y = hand_result.landmark[8].y * img_h
        return (x, y)

    def pinch_control_init(hand_result):
        """
        Initialize attributes for pinch gestures.

        Parameters
        ----------
        hand_result : Object
            Landmarks obtained from mediapipe.

        Returns
        -------
        None
        """
        Controller.pinchstartxcoord = hand_result.landmark[8].x
        Controller.pinchstartycoord = hand_result.landmark[8].y
        Controller.prevpinchlv = 0
        Controller.framecount = 0
        Controller.pinchlv = 0

    def pinch_control(hand_result, controlHorizontal, controlVertical):
        """
        Implementaion for pinch gesture.
        Compute displacment and call 'controlHorizontal' or 'controlVertical'
        for controlling functionality.

        Parameters
        ----------
        hand_result : Object
            Landmarks obtained from mediapipe.
        controlHorizontal : function
            Function to implement pinch gesture along horizontal direction.
        controlVertical : function
            Function to implement pinch gesture along vertical direction.

        Returns
        -------
        None
        """
        xdist = hand_result.landmark[8].x - Controller.pinchstartxcoord
        ydist = hand_result.landmark[8].y - Controller.pinchstartycoord

        if abs(ydist) > abs(xdist):
            Controller.pinchlv = ydist
            if Controller.pinchdirectionflag == True:
                Controller.pinch_control_init(hand_result)
            Controller.pinchdirectionflag = False
        else:
            Controller.pinchlv = xdist
            if Controller.pinchdirectionflag == False:
                Controller.pinch_control_init(hand_result)
            Controller.pinchdirectionflag = True

        if Controller.framecount == 5:
            Controller.framecount = 0
            if Controller.pinchdirectionflag == False:
                controlVertical()
            else:
                controlHorizontal()
        Controller.framecount += 1

    def handle_controls(gesture, hand_result, hand_label):
        """
        Implements all gesture functionality.

        Parameters
        ----------
        gesture : int
            Represent gesture corresponding to Enum 'Gest'.
        hand_result : Object
            Landmarks obtained from mediapipe.
        hand_label : int
            Represents multi-handedness corresponding to Enum 'HLabel'.

        Returns
        -------
        None
        """
        x, y = None, None
        if gesture != Gest.PALM:
            x, y = Controller.get_position(hand_result)

        # flag reset
        if gesture != Gest.FIST and Controller.grabflag:
            Controller.grabflag = False
            pyautogui.mouseUp(button="left")

        if gesture != Gest.PINCH_MAJOR and Controller.pinchmajorflag:
            Controller.pinchmajorflag = False

        if gesture != Gest.PINCH_MINOR and Controller.pinchminorflag:
            Controller.pinchminorflag = False
            Controller.key_release('w')
            Controller.key_release('a')
            Controller.key_release('s')
            Controller.key_release('d')

        # implementation
        if gesture == Gest.V_GEST:
            Controller.flag = True
            pyautogui.moveTo(x, y, duration=0.1)

        elif gesture == Gest.FIST:
            if not Controller.grabflag:
                Controller.grabflag = True
                pyautogui.mouseDown(button="left")
            pyautogui.moveTo(x, y, duration=0.1)

        elif gesture == Gest.MID and Controller.flag:
            pyautogui.click()
            Controller.flag = False

        elif gesture == Gest.INDEX and Controller.flag:
            pyautogui.click(button='right')
            Controller.flag = False

        elif gesture == Gest.TWO_FINGER_CLOSED and Controller.flag:
            pyautogui.doubleClick()
            Controller.flag = False

        elif gesture == Gest.PINCH_MINOR and hand_label == HLabel.MAJOR:
            if Controller.pinchminorflag == False:
                Controller.pinch_control_init(hand_result)
                Controller.pinchminorflag = True
            Controller.pinch_control(hand_result, Controller.scrollHorizontal, Controller.scrollVertical)

        elif gesture == Gest.PINCH_MINOR and hand_label == HLabel.MINOR:
            if Controller.pinchminorflag == False:
                Controller.pinch_control_init(hand_result)
                Controller.pinchminorflag = True
            if Controller.pinchdirectionflag:
                if Controller.pinchlv > 0:
                    Controller.key_press('a')
                else:
                    Controller.key_press('d')
            else:
                if Controller.pinchlv > 0:
                    Controller.key_press('w')
                else:
                    Controller.key_press('s')

        elif gesture == Gest.PINCH_MAJOR:
            if Controller.pinchmajorflag == False:
                Controller.pinch_control_init(hand_result)
                Controller.pinchmajorflag = True
            Controller.pinch_control(hand_result, Controller.changesystembrightness, Controller.changesystemvolume)

        elif gesture == Gest.PALM:
            if hand_label == HLabel.MINOR:
                Controller.key_release('w')
                Controller.key_release('a')
                Controller.key_release('s')
                Controller.key_release('d')

def get_label(hand):
    """
    return 'HLabel' corresponding to mediapipe 'handedness'.

    Parameters
    ----------
    hand : Object
        contains hand label obtained from mediapipe.

    Returns
    -------
    int
    """
    handedness_dict = MessageToDict(hand)
    if handedness_dict['classification'][0]['label'] == 'Right':
        return HLabel.MINOR
    else:
        return HLabel.MAJOR

def get_hand_label(results):
    """
    return 'HLabel' corresponding to each hand detected by mediapipe.

    Parameters
    ----------
    results : Object
        contains landmarks and hand labels obtained from mediapipe.

    Returns
    -------
    dict
    """
    hands_labels = {}
    for idx, hand_handedness in enumerate(results.multi_handedness):
        hand_label = get_label(hand_handedness)
        hands_labels[hand_label] = idx
    return hands_labels

# Main function
def main():
    cap = cv2.VideoCapture(0)
    with mp_hands.Hands(
            model_complexity=0,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5) as hands:

        handmajor = HandRecog(HLabel.MAJOR)
        handminor = HandRecog(HLabel.MINOR)

        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = hands.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.multi_hand_landmarks:
                hands_labels = get_hand_label(results)

                for hand_label, idx in hands_labels.items():
                    hand_landmarks = results.multi_hand_landmarks[idx]

                    if hand_label == HLabel.MAJOR:
                        handmajor.update_hand_result(hand_landmarks)
                        handmajor.set_finger_state()
                        gesture = handmajor.get_gesture()
                        Controller.handle_controls(gesture, hand_landmarks, hand_label)
                    else:
                        handminor.update_hand_result(hand_landmarks)
                        handminor.set_finger_state()
                        gesture = handminor.get_gesture()
                        Controller.handle_controls(gesture, hand_landmarks, hand_label)

                    mp_drawing.draw_landmarks(
                        image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            cv2.imshow('MediaPipe Hands', image)
            if cv2.waitKey(5) & 0xFF == 27:
                break
    cap.release()

if __name__ == "__main__":
    main()