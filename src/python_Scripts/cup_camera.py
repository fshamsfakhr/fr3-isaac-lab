"""Calibrated Clair color stream and camera-to-world transforms for cup tracking."""

from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from show_clair_rgb import CLAIR_RGB_TOPIC


def seconds(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


class ClairCamera:
    def __init__(self, node, on_image):
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, node)
        self.info = None
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(CameraInfo, CLAIR_RGB_TOPIC.replace("image_raw", "camera_info"),
                                 self.on_info, qos)
        node.create_subscription(Image, CLAIR_RGB_TOPIC, on_image, qos)

    def on_info(self, msg):
        self.info = msg

    def transform_for(self, msg):
        if self.info is None or (msg.width, msg.height) != (self.info.width, self.info.height):
            return None
        when = Time.from_msg(msg.header.stamp)
        try:
            if not self.tf.can_transform("world", msg.header.frame_id, when):
                when = Time()  # The current render's TF can arrive just after its image.
            tf = self.tf.lookup_transform("world", msg.header.frame_id, when)
        except TransformException:
            return None
        if abs(seconds(tf.header) - seconds(msg.header)) <= .10:
            return tf.transform
        return None
