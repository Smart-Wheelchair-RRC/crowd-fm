#!/usr/bin/env python3

import rospy
from kobuki_msgs.msg import SensorState
from geometry_msgs.msg import Twist


class CollisionChecker:
    def __init__(
        self,
    ):
        self.sub_collision = rospy.Subscriber("/mobile_base/sensors/core", SensorState, self.check_collision)
        self.sub_vel = rospy.Subscriber("/mobile_base/commands/velocity", Twist, self.vel_callback)

    def check_collision(self, msg: SensorState):
        if msg.bumper > 0 and self.current_linear_vel > 0.0:
            print("Collision")
            self.collision = True

        # if msg.wheel_drop == 3:
        #     self.toppled = True

    def vel_callback(self, msg: Twist):
        self.current_linear_vel = msg.linear.x


if __name__ == "__main__":
    rospy.init_node("CollisionChecker")

    CollisionChecker()

    while not rospy.is_shutdown:
        rospy.spin()
