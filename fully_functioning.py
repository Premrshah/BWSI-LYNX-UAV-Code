#!/usr/bin/env python3
"""
Line following with Picamera2 + MAVLink (PX4/Ardu* compatible)
MAVLink path mirrors the known-good implementation: serial0@921600, message intervals,
arm/takeoff/land via command_long, and velocity via set_position_target_local_ned
in BODY_OFFSET_NED with yaw rate.
"""




import cv2
import numpy as np
import time
import math
import threading
import json
from datetime import datetime
from pymavlink import mavutil
import argparse
from picamera2 import Picamera2
from cam import *
# --- CONFIGURATION PARAMETERS ---




# --- Vision Parameters
HSV_LOWER = np.array([0, 0, 230])
HSV_UPPER = np.array([179, 30, 255])
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 960
FRAME_RATE = 30
MORPH_KERNEL_SIZE = 5
MIN_LINE_AREA = 300




# --- Flight Control Parameters
TARGET_ALTITUDE = 0.75          # m
FORWARD_VELOCITY = 0.35          # m/s
KP_LATERAL = 0.0005              # lateral gain (vy command)
KP_YAW = 0.85                  # yaw-rate gain (deg/s per deg of error -> converted to rad/s)
LINE_LOSS_TIMEOUT = 3.0         # s
CONTROL_LOOP_RATE = 20          # Hz
KP_Z = 0.3




class FlightLogger:
   def __init__(self, flight_name="flight"):
       self.flight_name = f"{flight_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
       self.start_time = time.time()
       self.log_data = []
       self.total_points = 0
       self.detection_count = 0




   def log_data_point(self, mav_data, vision_data):
       timestamp = time.time()
       log_entry = {'timestamp': timestamp, **mav_data, **vision_data}
       self.log_data.append(log_entry)
       self.total_points += 1
       if vision_data.get('line_detected', False):
           self.detection_count += 1




   def save_log(self):
       if not self.log_data:
           print("No data to save.")
           return
       duration = time.time() - self.start_time
       detection_rate = (self.detection_count / self.total_points) * 100 if self.total_points else 0
       flight_info = {
           'name': self.flight_name,
           'duration': duration,
           'total_points': self.total_points,
           'detection_rate': detection_rate,
           'start_time': datetime.fromtimestamp(self.log_data[0]['timestamp']).isoformat(),
           'end_time': datetime.fromtimestamp(self.log_data[-1]['timestamp']).isoformat(),
       }
       full_log = {'flight_info': flight_info, 'data': self.log_data}
       filename = f"{self.flight_name}.json"
       with open(filename, 'w') as f:
           json.dump(full_log, f, indent=4)
       print(f"Flight log saved to: {filename}")




class VisionProcessor(threading.Thread):
   def __init__(self):
       super().__init__()
       self.daemon = True
       self.picam2 = None
       self.running = False
       self.lock = threading.Lock()
       self.line_detected = False
       self.lateral_error = 0.0   # pixels, + means line right of center
       self.angle_error = 0.0     # degrees, + means yaw right
       self.last_detection_time = 0




   def initialize_camera(self):
       #cv2.namedWindow('Live stream', cv2.WINDOW_NORMAL)
       print("Initializing Picamera2...")
       try:
           self.picam2 = Picamera2(1)
           config = self.picam2.create_video_configuration(main={"size": (IMAGE_WIDTH, IMAGE_HEIGHT)})
           self.picam2.configure(config)
           self.picam2.start()
           time.sleep(1)
           print("Picamera2 initialized successfully.")
           return True
       except Exception as e:
           print(f"Error: Cannot initialize Picamera2. {e}")
           return False




   def run(self):
       if not self.initialize_camera():
           self.running = False
           return
       self.running = True
       kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
       center_x = IMAGE_WIDTH // 2




       while self.running:
           frame = self.picam2.capture_array()
           frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
           #cv2.imshow("Live stream", frame)
           #cv2.waitKey(1)
          
           hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
           mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)
           mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
           mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)




           contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
           detected_this_frame = False




           if contours:
               largest = max(contours, key=cv2.contourArea)
               area = cv2.contourArea(largest)
               if area > MIN_LINE_AREA:
                   vx, vy, x, y = cv2.fitLine(largest, cv2.DIST_L2, 0, 0.01, 0.01)
                  
                   if vy < 0:
                       vx = -vx
                       vy = -vy


                   current_lateral_error = x - center_x
                   line_angle_rad = math.atan2(vy, vx)
                   line_angle_deg = math.degrees(line_angle_rad)
                   line_angle_deg += 180
                   angle_error = line_angle_deg -90
                   if angle_error > 180: angle_error -= 360
                   if angle_error < -180: angle_error += 360
                   angle_error = line_angle_deg- 90 # Error from vertical
                   angle_error = ((angle_error+180)%360)-180
                   if (angle_error > 0):
                       angle_error -= 180
                   elif (angle_error < 0):
                       angle_error += 180
                   with self.lock:
                       self.lateral_error = float(current_lateral_error)
                       self.angle_error = float(angle_error)
                       self.line_detected = True
                       self.last_detection_time = time.time()
                   detected_this_frame = True




           if not detected_this_frame:
               with self.lock:
                   self.line_detected = False




       if self.picam2:
           self.picam2.stop()
       cv2.destroyAllWindows()  # <== Add this to clean up the OpenCV window
       print("Vision thread stopped.")




   def get_vision_data(self):
       with self.lock:
           return {
               'line_detected': self.line_detected,
               'lateral_error': self.lateral_error,
               'angle_error': self.angle_error,
               'last_detection_time': self.last_detection_time
           }




   def stop(self):
       self.running = False




class DroneController:
   def __init__(self, device='/dev/serial0', baud=57600):
       print(f"Connecting MAVLink on {device} @ {baud}...")
       self.master = mavutil.mavlink_connection(device, baud=baud)
       print("Waiting for heartbeat...")
       self.master.wait_heartbeat()
       print("Heartbeat received!")
       # Request key message streams (100 ms = 10 Hz)
       self._set_interval(mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE,          100000)
       self._set_interval(mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED,100000)
       self._set_interval(mavutil.mavlink.MAVLINK_MSG_ID_SCALED_IMU,        100000)
       self._set_interval(mavutil.mavlink.MAVLINK_MSG_ID_SCALED_IMU2,       100000)
       self._set_interval(mavutil.mavlink.MAVLINK_MSG_ID_SCALED_IMU3,       100000)
       self._set_interval(mavutil.mavlink.MAVLINK_MSG_ID_DISTANCE_SENSOR,   100000)
       self.mav_data = {}




   def _set_interval(self, msg_id, usec):
       self.master.mav.command_long_send(
           self.master.target_system, self.master.target_component,
           mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
           0, msg_id, usec, 0, 0, 0, 0, 0
       )




   # --- Basic commands (match the known-good pattern) ---
   def arm(self):
       self.master.mav.command_long_send(
           self.master.target_system, self.master.target_component,
           mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
           0, 1, 0, 0, 0, 0, 0, 0
       )
       print("Arming command sent.")




   def disarm(self):
       self.master.mav.command_long_send(
           self.master.target_system, self.master.target_component,
           mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
           0, 0, 0, 0, 0, 0, 0, 0
       )
       print("Disarm command sent.")




   def takeoff(self, vz=0.25, z = 0.5):
       self.master.mav.command_long_send(
           self.master.target_system, self.master.target_component,
           mavutil.mavlink.MAV_CMD_NAV_TAKEOFF_LOCAL,
           0, 0, vz, 0.0, 0, 0, z
       )
       time.sleep(2)
       self.set_velocity_body(0,0,0,0)
       print(f"Takeoff to {vz} m sent.")




   def land(self):
       self.master.mav.command_long_send(
           self.master.target_system, self.master.target_component,
           mavutil.mavlink.MAV_CMD_NAV_LAND,
           0, 0, 0, 0, 0, 0, 0, 0
       )
       print("Land command sent.")




   def set_velocity_body(self, vx, vy, vz, yaw_rate_rad):
       # Ignore pos (x,y,z), accel (ax,ay,az), yaw; use velocity + yaw_rate
       type_mask = (mavutil.mavlink.POSITION_TARGET_TYPEMASK_X_IGNORE |
                    mavutil.mavlink.POSITION_TARGET_TYPEMASK_Y_IGNORE |
                    mavutil.mavlink.POSITION_TARGET_TYPEMASK_Z_IGNORE |
                    mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE |
                    mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE |
                    mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE |
                    mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_IGNORE)
       time_boot_ms = int(round(time.monotonic() * 1000))
       self.master.mav.set_position_target_local_ned_send(
           time_boot_ms,
           self.master.target_system,
           self.master.target_component,
           mavutil.mavlink.MAV_FRAME_BODY_NED,
           type_mask,
           0, 0, 0,                # position (ignored)
           float(vx), float(vy), float(vz),
           0, 0, 0,                # accel (ignored)
           0, float(yaw_rate_rad)
       )




   def get_mavlink_data(self):
       while True:
           msg = self.master.recv_match(type=['ATTITUDE', 'LOCAL_POSITION_NED', 'SYS_STATUS'], blocking=False)
           if not msg:
               break
           t = msg.get_type()
           if t == 'ATTITUDE':
               self.mav_data['yaw'] = msg.yaw
               self.mav_data['yaw_rate'] = msg.yawspeed
           elif t == 'LOCAL_POSITION_NED':
               # velocities in NED (m/s)
               self.mav_data['vx_body'] = msg.vx
               self.mav_data['vy_body'] = msg.vy
               self.mav_data['altitude_abs'] = -msg.z  # z is down in NED
           elif t == 'SYS_STATUS':
               self.mav_data['battery_voltage'] = msg.voltage_battery / 1000.0
       # defaults
       self.mav_data.setdefault('yaw', 0.0)
       self.mav_data.setdefault('yaw_rate', 0.0)
       self.mav_data.setdefault('vx_body', 0.0)
       self.mav_data.setdefault('vy_body', 0.0)
       self.mav_data.setdefault('battery_voltage', 0.0)
       self.mav_data.setdefault('altitude_abs', 0.0)
       return self.mav_data




def main():
   ar = ArProcessor()
   ar.start()
   time.sleep(2)
   if not ar.running:
       raise RuntimeError("AR thread didn’t start properly.")


   parser = argparse.ArgumentParser()
   parser.add_argument('--device', default='/dev/serial0', help='Serial device, e.g. /dev/serial0 or /dev/ttyAMA0')
   parser.add_argument('--baud', type=int, default=57600, help='Baud rate')
   args = parser.parse_args()




   bot_cam = VisionProcessor()
   drone = DroneController(device=args.device, baud=args.baud)
   logger = FlightLogger()


   try:
       bot_cam.start()
       time.sleep(2)
       if not bot_cam.running:
           raise RuntimeError("Failed to start vision processor. Check camera connection.")




       # Arm + takeoff using the working MAVLink sequence
       #drone.arm()
       #time.sleep(3.0)
       #drone.takeoff(altitude=TARGET_ALTITUDE)




       # Wait until near target altitude using LOCAL_POSITION_NED (z down)
       #t0 = time.time()
       #while time.time() - t0 < 7.0:
           #data = drone.get_mavlink_data()
           #if data['altitude_abs'] >= TARGET_ALTITUDE * 0.9:
               #print("Target altitude reached.")
               #break
           #time.sleep(0.1)




       print("\n--- Starting Line Following Mission ---")
       print("Press Ctrl+C to land and exit.")
       dt = 1.0 / CONTROL_LOOP_RATE
       last = time.time()




       while True:
           now = time.time()
           if now - last < dt:
               time.sleep(0.001)
               continue
           last = now




           vision_data = bot_cam.get_vision_data()
           mav_data = drone.get_mavlink_data()
           logger.log_data_point(mav_data, vision_data)
           data = ar.get_data()
           tag_id, fc_x, fc_y, fc_z = values(data)
           
              
           if (vision_data['line_detected'] and (time.time() - vision_data['last_detection_time'] < LINE_LOSS_TIMEOUT)) or (fc_z < 4 and(fc_z != 0)):
               vy_cmd = KP_LATERAL * vision_data['lateral_error']            # pixels * gain -> m/s
               yaw_rate_cmd_deg = KP_YAW * vision_data['angle_error']        # deg/s
               yaw_rate_cmd_rad = math.radians(yaw_rate_cmd_deg)
            

               z_error = -fc_y + 0.5
               z_vel = -KP_Z * z_error
               
               print(f"tag id: {tag_id} + Z error: {z_error} + z_vel: {z_vel}")

               if tag_id == 0:
                   drone.set_velocity_body(FORWARD_VELOCITY, vy_cmd, z_vel, yaw_rate_cmd_rad)
               else:
                   drone.set_velocity_body(0.07, vy_cmd, z_vel, yaw_rate_cmd_rad)
               print(f"Line | LatErr: {vision_data['lateral_error']:.1f}px  AngErr: {vision_data['angle_error']:.1f} Vx: {FORWARD_VELOCITY:.2f}  Vy: {vy_cmd:.2f}  YawRate: {yaw_rate_cmd_rad:.2f} rad/s")


           else:
               # Hover (zero velocity + zero yaw rate)
               drone.set_velocity_body(0.0, 0.0, 0.0, 0.0)
               ago = time.time() - vision_data['last_detection_time']
               print(f"Line lost for {ago:.1f}s. Hovering.")


           #img  = data["img_processed"]


           #if DISPLAY and img is not None:
               #cv2.imshow("Aruco Tags", img)
               #cv2.waitKey(1)






              




   except KeyboardInterrupt:
       print("\nKeyboard interrupt detected. Landing...")
   except Exception as e:
       print(f"\nError: {e}\nLanding for safety...")
   finally:
       ar.stop()
       ar.join()
       #cv2.destroyAllWindows()
       print("Stopping vision processor...")
       bot_cam.stop()
       bot_cam.join()
       print("Landing drone...")
       drone.land()
       time.sleep(5)
       print("Disarming...")
       drone.disarm()
       print("Saving flight log...")
       logger.save_log()
       print("Mission complete.")




if __name__ == '__main__':
   main()





















