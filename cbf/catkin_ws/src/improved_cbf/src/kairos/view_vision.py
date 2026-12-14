import rospy, cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

bridge = CvBridge()

def cb(msg):
    img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
    cv2.imshow('Image', img)
    cv2.waitKey(1)

rospy.init_node('quick_image_viewer', anonymous=True)
#sub = rospy.Subscriber('/vision/segmented_image', Image, cb, queue_size=1)
sub = rospy.Subscriber('/vision/safety_image', Image, cb, queue_size=1)
rospy.spin()