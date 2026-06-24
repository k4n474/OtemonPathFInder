from robot import robot
from camera_detector import FRAME_SIZE, PiColorDetector
import time
from gyro import get_angle, reset_angle, close_gyro
from ultrasound import us_get, dis_get, us_back_get, dis_back_get


TIMEOUT_SECONDS = 30
FAR_OBJECT_AREA_MAX = 3500
detector = PiColorDetector(enable_recording=True, detect_boundary_enabled=False)
r = robot()


def set_boundary_detection(enabled):
    detector.detect_boundary_enabled = enabled


def set_object_detection(enabled):
    detector.detect_objects_enabled = enabled

class PIDController:
    def __init__(self, kp=0.1, ki=0.01, kd=0.05, integral_limit=None):
        """
        PID制御器
        
        Args:
            kp: 比例ゲイン
            ki: 積分ゲイン
            kd: 微分ゲイン
            integral_limit: 積分値の上限。Noneなら制限なし
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.prev_error = 0
        self.integral = 0
    
    def update(self, error, dt=None):
        """
        エラーに基づいて制御出力を計算
        
        Args:
            error: 目標値との誤差
            dt: 前回更新からの経過時間。Noneなら従来通り1ステップとして扱う
            
        Returns:
            float: 制御出力
        """
        if dt is None:
            self.integral += error
            derivative = error - self.prev_error
        else:
            dt = max(dt, 0.001)
            self.integral += error * dt
            derivative = (error - self.prev_error) / dt

        if self.integral_limit is not None:
            self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))

        self.prev_error = error
        
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return output
    
    def reset(self):
        """PIDコントローラーをリセット"""
        self.prev_error = 0
        self.integral = 0

def detect_obj(item="color"):
    """
    今の画面で一番大きく見えているオブジェクトを1回だけ検知して返す。

    Args:
        item: 返したい情報。
              "color", "width", "height", "center", "area", "bbox", "object", "all"

    Returns:
        見つからない場合は None
    """
    result = detector.process_once()
    primary = result["primary_detection"]

    if primary is None:
        return None

    color_name, obj = primary

    if item == "color":
        return color_name
    if item == "width":
        return obj["size"][0]
    if item == "height":
        return obj["size"][1]
    if item == "center":
        return obj["center"]
    if item == "area":
        return obj["area"]
    if item == "bbox":
        return obj["bbox"]
    if item == "object":
        return obj
    if item == "all":
        return color_name, obj

    raise ValueError('item must be "color", "width", "height", "center", "area", "bbox", "object", or "all"')

def classify_obj_position(obj):
    """
    検出したオブジェクトを6箇所のどれかに分類する。

    戻り値:
        "右手前", "左手前", "右真ん中", "左真ん中", "右奥", "左奥"
    """
    frame_width, frame_height = FRAME_SIZE
    center_x, center_y = obj["center"]
    area = obj["area"]

    side = "右" if center_x >= frame_width / 2 else "左"

    if center_y >= frame_height / 2:
        depth = "手前"
    elif center_y <= frame_height * 3 / 4 and area <= FAR_OBJECT_AREA_MAX:
        depth = "奥"
    else:
        depth = "真ん中"

    return side + depth

def detect_obj_positions(max_objects=2):
    """
    今の画面で見えている赤/緑オブジェクトの位置を最大 max_objects 個返す。

    Returns:
        [
            {
                "color": "red" or "green",
                "position": "右手前" など,
                "center": (x, y),
                "area": 面積,
                "size": (w, h),
                "object": 検出情報全体,
            },
            ...
        ]
        見つからない場合は [] を返す。
    """
    result = detector.process_once()
    candidates = []
    for color_name, objects in (
        ("red", result["red_objects"]),
        ("green", result["green_objects"]),
    ):
        for color_index, obj in enumerate(objects, start=1):
            candidates.append((color_name, color_index, obj))

    candidates.sort(key=lambda item: item[2]["area"], reverse=True)
    positions = []
    for color_name, color_index, obj in candidates[:max_objects]:
        positions.append(
            {
                "color": color_name,
                "color_index": color_index,
                "position": classify_obj_position(obj),
                "center": obj["center"],
                "area": obj["area"],
                "size": obj["size"],
                "object": obj,
            }
        )

    return positions

def position_to_number(position):
    """
    位置の文字を試合用の番号に変換する。

    0: なし
    1: 左手前
    2: 右手前
    3: 左真ん中
    4: 右真ん中
    5: 左奥
    6: 右奥
    """
    position_numbers = {
        "左手前": 1,
        "右手前": 2,
        "左真ん中": 3,
        "右真ん中": 4,
        "左奥": 5,
        "右奥": 6,
    }
    return position_numbers.get(position, 0)

def detect_obj_position_numbers():
    """
    赤2個、緑2個の位置を番号で返す。

    Returns:
        tuple[int, int, int, int]:
            (赤1の位置, 赤2の位置, 緑1の位置, 緑2の位置)

    位置番号:
        0: なし
        1: 左手前
        2: 右手前
        3: 左真ん中
        4: 右真ん中
        5: 左奥
        6: 右奥

    例:
        右手前に緑、左奥に緑がある場合は (0, 0, 2, 5)
    """
    result = detector.process_once()
    red_positions = [0, 0]
    green_positions = [0, 0]

    for index, obj in enumerate(result["red_objects"][:2]):
        red_positions[index] = position_to_number(classify_obj_position(obj))

    for index, obj in enumerate(result["green_objects"][:2]):
        green_positions[index] = position_to_number(classify_obj_position(obj))

    return (
        red_positions[0],
        red_positions[1],
        green_positions[0],
        green_positions[1],
    )

def detect_boundary(item="all"):
    """
    今の画面で床と正面壁の境界線を1回だけ検知して返す。

    Args:
        item: 返したい情報。
              "all", "line", "angle", "y", "confidence"

    Returns:
        見つからない場合は None
    """
    was_boundary_enabled = detector.detect_boundary_enabled
    was_objects_enabled = detector.detect_objects_enabled
    set_object_detection(False)
    set_boundary_detection(True)
    try:
        result = detector.process_once()
    finally:
        set_boundary_detection(was_boundary_enabled)
        set_object_detection(was_objects_enabled)

    boundary = result["boundary"]

    if boundary is None:
        return None

    if item == "all":
        return boundary
    if item == "line":
        return boundary["line"]
    if item == "angle":
        return boundary["angle_deg"]
    if item == "y":
        return boundary["y_at_center"]
    if item == "confidence":
        return boundary["confidence"]

    raise ValueError('item must be "all", "line", "angle", "y", or "confidence"')

def wait_boundary(timeout=TIMEOUT_SECONDS, min_confidence=0.12):
    """
    信頼度が十分な境界線が見つかるまで待つ。

    Returns:
        dict | None: 境界線情報。タイムアウトしたら None
    """
    start_time = time.time()
    while time.time() - start_time < timeout:
        boundary = detect_boundary("all")
        if boundary is None:
            print("境界線が見つかりません", end="\r")
            continue

        print(
            f"境界 y: {boundary['y_at_center']} | "
            f"傾き: {boundary['angle_deg']}° | "
            f"信頼度: {boundary['confidence']}",
            end="\r",
        )
        if boundary["confidence"] >= min_confidence:
            print()
            return boundary

    print(f"\nタイムアウト: {timeout}秒以内に境界線が安定しませんでした")
    return None

def wall_straight(power, target_distance):
    """
    壁と床の境界線の傾きに合わせてステアリングを切りながら前進する。

    境界線の角度がプラスなら右、マイナスなら左に切るPID制御。
    超音波センサーで壁との距離が target_distance cm 以下になったら停止する。

    Args:
        power: 後輪モーターの前進出力
        target_distance: 停止する壁までの距離(cm)

    Returns:
        float | None: 停止時の距離。タイムアウトしたら None
    """
    kp = 3
    ki = 0.1
    kd = 2
    max_angle = 30
    last_servo_angle = 0
    pid = PIDController(kp=kp, ki=ki, kd=kd)
    start_time = time.monotonic()
    unk = 0

    try:
        r.forward(power)
        while time.monotonic() - start_time < TIMEOUT_SECONDS:
            print(unk)
            print("です")
            unk += 1
            boundary = detect_boundary("all")
            if boundary is not None:
                wall_angle = boundary["angle_deg"]
                servo_angle = pid.update(wall_angle)
                servo_angle = max(-max_angle, min(max_angle, servo_angle))
                last_servo_angle = servo_angle
                r.set_angle(servo_angle)
            else:
                wall_angle = None
                r.set_angle(last_servo_angle)

            distance = us_get()
            if distance is None:
                print("距離を測定できません", end="\r")
                continue

            if wall_angle is None:
                print(
                    f"距離: {distance:.2f} cm / 目標: {target_distance} cm以下 | "
                    f"境界なし | 角度: {last_servo_angle:.1f}",
                    end="\r",
                )
            else:
                print(
                    f"距離: {distance:.2f} cm / 目標: {target_distance} cm以下 | "
                    f"壁角度: {wall_angle:.1f} | ステア: {last_servo_angle:.1f}",
                    end="\r",
                )

            if distance <= target_distance:
                print(f"\n目標距離以下になりました: {distance:.2f} cm")
                r.stop()
                r.set_angle(0)
                return distance

        print(f"\nタイムアウト: {TIMEOUT_SECONDS}秒以内に目標距離以下になりませんでした")
        r.stop()
        r.set_angle(0)
        return None

    except KeyboardInterrupt:
        print("\n中断されました")
        r.stop()
        r.set_angle(0)
        raise

def gyro_straight(power, deg, duration):
    """
    ジャイロのZ角度をPID制御で保ちながら前進する。

    Args:
        power: 後輪モーターの前進出力
        deg: 保持したいZ角度
        duration: 前進する秒数
    """
    kp = 1
    ki = 0.01
    kd = 0.05
    max_angle = 40
    pid = PIDController(kp=kp, ki=ki, kd=kd, integral_limit=200)
    pid.prev_error = deg - get_angle("z")
    start_time = time.monotonic()
    last_time = start_time
    r.forward(power)
    while time.monotonic() - start_time < duration:
        now = time.monotonic()
        dt = now - last_time
        last_time = now

        current_angle = get_angle("z")
        error = deg - current_angle
        servo_angle = pid.update(error, dt)
        servo_angle = max(-max_angle, min(max_angle, servo_angle))
        r.set_angle(servo_angle)
    r.stop()

def gyro_back(power, deg, duration):
    start_time = time.monotonic()
    r.backward(power)
    while time.monotonic() - start_time < duration:
        zan = get_angle("z")
        zan -= deg
        if zan * 5 >= 40:
            zan = 40 / 5
        elif zan * 5 <= -40:
            zan = -40 / 5
        r.set_angle(zan * 5)
    r.stop()

def gyro_straight_until_distance(power, deg, target_distance):
    """
    ジャイロで角度を保ちながら前進し、超音波距離がtarget_distance cm以下になったら止まる。
    """
    unk = 0
    start_time = time.monotonic()
    r.forward(power)
    while time.monotonic() - start_time < TIMEOUT_SECONDS:
        print(unk)
        unk += 1
        zan = get_angle("z")
        zan -= deg
        if zan * -2 >= 40:
            zan = 40 / -2
        elif zan * -2 <= -40:
            zan = 40 / 2
        r.set_angle(zan * -2)

        distance = us_get()
        if distance is None:
            # print("距離を測定できません", end="\r")
            continue

        # print(f"距離: {distance:.2f} cm / 目標: {target_distance} cm以下 | z: {zan:.1f}", end="\r")
        if distance <= target_distance:
            # print(f"\n目標距離以下になりました: {distance:.2f} cm")
            r.stop()
            return distance

    # print(f"\nタイムアウト: {TIMEOUT_SECONDS}秒以内に目標距離以下になりませんでした")
    r.stop()
    return None

def gyro_back_until_distance(power, deg, target_distance):
    """
    ジャイロで角度を保ちながら後退し、超音波距離がtarget_distance cm以上になったら止まる。
    """
    start_time = time.monotonic()
    r.backward(power)
    while time.monotonic() - start_time < TIMEOUT_SECONDS:
        zan = get_angle("z")
        zan -= deg
        if zan * 2 >= 40:
            zan = 40 / 2
        elif zan * 2 <= -40:
            zan = -40 / 2
        r.set_angle(zan * 2)

        distance = dis_get(10)
        if distance is None:
            # print("距離を測定できません", end="\r")
            continue

        # print(f"距離: {distance:.2f} cm / 目標: {target_distance} cm以上 | z: {zan:.1f}", end="\r")
        if distance >= target_distance:
            # print(f"\n目標距離以上になりました: {distance:.2f} cm")
            r.stop()
            return distance

    # print(f"\nタイムアウト: {TIMEOUT_SECONDS}秒以内に目標距離以上になりませんでした")
    r.stop()
    return None

def gyro_straight_until_width(power, deg, target_width):
    start_time = time.monotonic()
    r.forward(power)
    while time.monotonic() - start_time < TIMEOUT_SECONDS:
        zan = get_angle("z")
        zan -= deg
        if zan * -2 >= 40:
            zan = 40 / -2
        elif zan * -2 <= -40:
            zan = 40 / 2
        r.set_angle(zan * -2)

        result = detector.process_once()
        primary = result["primary_detection"]

        if primary is None:
            print("オブジェクトが見つかりません", end="\r")
            continue

        color_name, obj = primary
        current_width = obj["size"][0]
        print(f"幅: {current_width}px / 目標: {target_width}px | z: {zan:.1f}", end="\r")

        if current_width >= target_width:
            print(f"\n目標幅に達しました: {current_width}px")
            r.stop()
            return color_name

    print(f"\nタイムアウト: {TIMEOUT_SECONDS}秒以内に目標幅に達しませんでした")
    r.stop()
    return None

def gyro_straight_until_back_distance(power, deg, target_distance):
    """
    ジャイロで角度を保ちながら前進し、超音波距離がtarget_distance cm以下になったら止まる。
    """
    start_time = time.monotonic()
    r.forward(power)
    while time.monotonic() - start_time < TIMEOUT_SECONDS:
        zan = get_angle("z")
        zan -= deg
        if zan * -2 >= 40:
            zan = 40 / -2
        elif zan * -2 <= -40:
            zan = 40 / 2
        r.set_angle(zan * -2)

        distance = dis_back_get(10)
        if distance is None:
            print("距離を測定できません", end="\r")
            continue

        print(f"距離: {distance:.2f} cm / 目標: {target_distance} cm以上 | z: {zan:.1f}", end="\r")
        if distance >= target_distance:
            print(f"\n目標距離以上になりました: {distance:.2f} cm")
            r.stop()
            return distance
        
    print(f"\nタイムアウト: {TIMEOUT_SECONDS}秒以内に目標距離以下になりませんでした")
    r.stop()
    return None

def gyro_back_until_back_distance(power, deg, target_distance):
    """
    ジャイロで角度を保ちながら後退し、超音波距離がtarget_distance cm以上になったら止まる。
    """
    start_time = time.monotonic()
    r.backward(power)
    while time.monotonic() - start_time < TIMEOUT_SECONDS:
        zan = get_angle("z")
        zan -= deg
        if zan * 2 >= 40:
            zan = 40 / 2
        elif zan * 2 <= -40:
            zan = -40 / 2
        r.set_angle(zan * 2)

        distance = dis_back_get(10)
        if distance is None:
            print("距離を測定できません", end="\r")
            continue

        print(f"距離: {distance:.2f} cm / 目標: {target_distance} cm以上 | z: {zan:.1f}", end="\r")
        if distance <= target_distance:
            print(f"\n目標距離以上になりました: {distance:.2f} cm")
            r.stop()
            return distance

    print(f"\nタイムアウト: {TIMEOUT_SECONDS}秒以内に目標距離以上になりませんでした")
    r.stop()
    return None

def gyro_turn(power, ste, deg):
    zan = get_angle("z")
    r.set_angle(ste)
    if power > 0:
        r.forward(power)
    elif power < 0:
        r.backword(power * -1)
    if deg > zan:
        while deg > zan:
            zan = get_angle("z")
    elif deg < zan:
        while deg < zan:
            zan = get_angle("z")
    r.stop()

def yokeru(pattern, deg):
    if pattern == 1:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,2)

    elif pattern == 2:
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,2)

    elif pattern == 3:
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,1)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)

    elif pattern == 4:
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)

    elif pattern == 5:
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)

    elif pattern == 6:
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)

    elif pattern == 7:
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,2)

    elif pattern == 8:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,2)

    elif pattern == 9:
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)

    elif pattern == 10:
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,1)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)

    elif pattern == 11:
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)

    elif pattern == 12:
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)

    elif pattern == 13:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)

    elif pattern == 14:
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,1)
        gyro_turn(75,25,40 - deg)
        gyro_turn(75,-25,0 - deg)
        

    elif pattern == 15:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_turn(75,-25,-65 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,1)

    elif pattern == 16:
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,1)
        gyro_turn(75,25,40 - deg)
        gyro_turn(75,-25,0 - deg)

    elif pattern == 17:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_turn(75,-25,-65 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,1)

    elif pattern == 18:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)

    elif pattern == 19:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)

    elif pattern == 20:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_turn(75,25,65 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,1)

    elif pattern == 21:
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,1)
        gyro_turn(75,-25,-40 - deg)
        gyro_turn(75,25,0 - deg)

    elif pattern == 22:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_turn(75,25,65 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,1)

    elif pattern == 23:
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,1)
        gyro_turn(75,-25,-40 - deg)
        gyro_turn(75,25,0 - deg)

    elif pattern == 24:
        gyro_turn(75,25,40 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,-25,-40 - deg)
        gyro_turn(75,25,0 - deg)
    
    elif pattern == 25:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)

    elif pattern == 26:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_turn(75,25,55 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,1)
    
    elif pattern == 27:
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_turn(75,-25,-50 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,0.5)
        gyro_turn(75,25,30 - deg)
        gyro_turn(75,-25,0 - deg)


    elif pattern == 28:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_turn(75,25,55 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,1)

    elif pattern == 29:
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_turn(75,-25,-50 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,0.5)
        gyro_turn(75,25,30 - deg)
        gyro_turn(75,-25,0 - deg)
    
    elif pattern == 30:
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)

    elif pattern == 31:
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,25,20 - deg)
        gyro_turn(75,-25,0 - deg)

    elif pattern == 32:
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_turn(75,25,50 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,0.5)
        gyro_turn(75,-25,-30 - deg)
        gyro_turn(75,25,0 - deg)

    elif pattern == 33:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_turn(75,-25,-55 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,1)

    elif pattern == 34:
        gyro_turn(75,-25,-20 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_turn(75,25,50 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,0.5)
        gyro_turn(75,-25,-30 - deg)
        gyro_turn(75,25,0 - deg)

    elif pattern == 35:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)
        # gyro_straight(50,0,1)
        gyro_turn(75,-25,-55 - deg)
        gyro_turn(75,25,0 - deg)
        gyro_straight(50,0 - deg,1)

    elif pattern == 36:
        gyro_back(60,0 - deg,0.3)
        time.sleep(0.3)
        gyro_turn(75,25,45 - deg)
        gyro_turn(75,-25,0 - deg)
        gyro_straight(50,0 - deg,2)
        gyro_turn(75,-25,-45 - deg)
        gyro_turn(75,25,0 - deg)

    else:
        print("I don't know this pattern")
        gyro_straight(60,0 - deg,2)

def itigime(deg):
    if dis_get() < 60:
        gyro_back_until_distance(30,deg,55)
    elif dis_get() > 60:
        gyro_straight_until_distance(20,deg,65)

    wall_straight(30,20)

    r.brake()


    time.sleep(0.2)

    reset_angle()

    if dis_get() < 15:
        gyro_back_until_distance(-15,0,15)
    r.brake()

    


    print(dis_get())

    gyro_turn(-30,-30,25)
    gyro_turn(60,30,45)
    gyro_turn(-30,-30,67.5)
    gyro_turn(60,30,90)
    

    r.brake()

    time.sleep(0.1)

    if dis_back_get() < 60:
        gyro_straight_until_back_distance(35,90,60)
    elif dis_back_get() > 60:
        gyro_back_until_back_distance(0,90,60)
    r.brake()

def identify_pattern():
    red1, red2, green1, green2 = detect_obj_position_numbers()
    print(red1, red2 ,green1, green2)
    if (red1 == 3 or red1 == 4) and (red2 == 5 or red2 == 6):
        red2 = 0
    elif (green1 == 3 or green1 == 4) and (green2 == 5 or green2 == 6):
        green2 = 0
    elif (red1 == 3 or red1 == 4) and (green1 == 5 or green1 == 6):
        green1 = 0
    elif (green1 == 3 or green1 == 4) and (red1 == 5 or red1 == 6):
        red1 = 0
    nop = 0
    pattern = 0
    # 赤が存在する
    if red1 != 0: 
        # 赤が2本ある
        if red2 != 0:
            nop = 20
        # 赤と緑の2本ある
        elif green1 != 0:
            nop = 11
        # 赤が1本ある
        else:
            nop = 10
    
    #　緑が存在する
    elif green1 != 0: 
        # 緑が2ある
        if green2 != 0:
            nop = 2
        # 緑が1本ある
        else:
            nop = 1




    if nop == 1:
        if green1 == 1:
            pattern = 1
        elif green1 == 2:
            pattern = 7
        elif green1 == 3:
            pattern = 3
        elif green1 == 4:
            pattern = 9
        elif green1 == 5:
            pattern = 5
        elif green1 == 6:
            pass
    
    elif nop == 10:
        if red1 == 1:
            pattern = 2
        elif red1 == 2:
            pattern = 8
        elif red1 == 3:
            pattern = 4
        elif red1 == 4:
            pattern = 10
        elif red1 == 5:
            pattern = 6
        elif red1 == 6:
            pass

    elif nop == 2:
        if green1 == 1:
            if green2 == 6:
                pattern = 19
            elif green2 == 5:
                pattern = 25
        elif green1 == 2:
            if green2 == 6:
                pattern = 31
            elif green2 == 5:
                pattern = 13

    elif nop == 20:
        if red1 == 1:
            if red2 == 6:
                pattern = 24
            elif red2 == 5:
                pattern = 30
        elif red1 == 2:
            if red2 == 6:
                pattern = 36
            elif red2 == 5:
                pattern = 18
    
    elif nop == 11:
        if green1 == 1:
            if red1 == 6:
                pattern = 20
            elif red1 == 5:
                pattern = 26
        elif green1 == 2:
            if red1 == 6:
                pattern = 32
            elif red1 == 5:
                pattern = 14
        elif red1 == 1:
            if green1 == 6:
                pattern = 21
            elif green1 == 5:
                pattern = 27
        elif red1 == 2:
            if green1 == 6:
                pattern = 33
            elif green1 == 5:
                pattern = 15
    
    return pattern

def open_challenge():
    reset_angle()
    gyro_straight_until_distance(40,0,70)
    r.brake()
    time.sleep(0.5)
    wall_straight(30,20)
    r.brake()
    time.sleep(0.3)
    reset_angle()
    gyro_back(30,0,0.75)
    gyro_turn(40,25,90)


    for i in range(11):
        gyro_straight_until_distance(40,90,70)
        r.brake()
        time.sleep(0.5)
        wall_straight(30,20)
        r.brake()
        time.sleep(0.3)
        reset_angle()
        gyro_back(30,0,0.75)
        gyro_turn(40,25,90)

def obstacle_challenge():
    reset_angle()
    time.sleep(1)
    pattern = identify_pattern()
    print(pattern)
    yokeru(pattern,0)
    r.brake()
    itigime(0)


    for i in range(7):
        time.sleep(1)
        pattern = identify_pattern()
        print(pattern)
        yokeru(pattern,-90)
        itigime(90)


def select_front_object(result):
    """検出結果から、画面の一番下に映っている物体を選ぶ。"""
    selected_color = None
    selected_object = None

    candidates = []
    for red_object in result["red_objects"]:
        candidates.append(("red", red_object))

    for green_object in result["green_objects"]:
        candidates.append(("green", green_object))

    for color_name, obj in candidates:
        if selected_object is None:
            selected_color = color_name
            selected_object = obj
            continue

        object_y = obj["center"][1]
        selected_y = selected_object["center"][1]

        is_lower = object_y > selected_y
        is_same_height = object_y == selected_y
        is_larger = obj["area"] > selected_object["area"]

        if is_lower or (is_same_height and is_larger):
            selected_color = color_name
            selected_object = obj

    return selected_color, selected_object


def untiunti(duty_cycle, straight_seconds=0.6, back_seconds=0.6):
    """
    一番手前に見えているオブジェクトに合わせてPID制御しながら前進する。

    赤なら中心Xが左から80px、緑なら中心Xが右から80pxになるように曲がる。
    オブジェクトの縦幅が130px以上になった時に端から90px以上離れていたら、
    back_seconds 秒だけバックしてPID制御をやり直す。
    十分端に寄っていたらステアリングを戻し、straight_seconds 秒だけ直進する。
    """
    frame_width = FRAME_SIZE[0]
    red_target_x = 90
    green_target_x = frame_width - 90
    max_angle = 30
    kp = 0.3
    ki = 0
    kd = 0.01
    pid = PIDController(kp=kp, ki=ki, kd=kd, integral_limit=300)
    last_time = time.monotonic()
    ab = 0

    try:
        r.set_angle(0)
        r.forward(duty_cycle)
        while True:
            result = detector.process_once()
            color_name, obj = select_front_object(result)

            if obj is None:
                # オブジェクトが映らなくなったため停止
                r.stop()
                r.set_angle(0)
                return None

            center_x, center_y = obj["center"]
            current_height = obj["size"][1]

            if current_height >= 90:
                if color_name == "red":
                    too_far_from_edge = center_x > 135
                else:
                    too_far_from_edge = center_x < frame_width - 135

                if too_far_from_edge:
                    # バックする
                    ab = 1
                    r.set_angle(0)
                    r.backward(40)
                    time.sleep(back_seconds)
                        

                    pid.reset()
                    last_time = time.monotonic()
                    r.set_angle(0)
                    r.forward(duty_cycle)
                    continue

                # 通り過ぎる
                r.set_angle(0)
                r.forward(duty_cycle)
                time.sleep(back_seconds)

                # 関数終了
                r.stop()
                r.set_angle(0)
                return color_name

            if color_name == "red":
                if ab == 0:
                    print("unt")
                    target_x = 35.8+6800/(current_height+1.2)
                else:
                    target_x = red_target_x
            else:
                if ab == 0:
                    print("Unt")
                    target_x = 480-(35.8+6800/(current_height+1.2))
                else:
                    target_x = green_target_x

            error = center_x - target_x

            now = time.monotonic()
            dt = now - last_time
            last_time = now

            servo_angle = pid.update(error, dt)
            if servo_angle > max_angle:
                servo_angle = max_angle
            elif servo_angle < -max_angle:
                servo_angle = -max_angle

            r.set_angle(servo_angle)
            r.forward(duty_cycle)


    except KeyboardInterrupt:
        print("\n中断されました")
        r.stop()
        r.set_angle(0)
        raise

def find_obj(duty_cycle, rd):
    """
    オブジェクトが画面に映るまで、ステアリングを右に切って前進し続ける。

    Returns:
        str | None: 見つけた色名。中断されたら None
    """
    steering_angle=30
    try:
        if rd == 0:
            r.set_angle(steering_angle)
        else:
            r.set_angle(steering_angle * -1)
        r.forward(duty_cycle)

        while True:
            result = detector.process_once()
            primary = result["primary_detection"]

            if primary is not None:
                color_name, obj = primary
                center_x, center_y = obj["center"]
                width, height = obj["size"]
                r.stop()
                r.set_angle(0)
                return color_name

    except KeyboardInterrupt:
        print("\n中断されました")
        r.stop()
        r.set_angle(0)
        raise


def main():
    print("robot init")
    try:
        detector.start()
        if detector.recording_path is not None:
            print(f"録画開始: {detector.recording_path}")
    
        while True:
            find_obj(70, 1)
            untiunti(50)
        
        
       


        

        
            


            







    

    except KeyboardInterrupt:
        print("\nCtrl+C を受け付けたため終了します")
        r.stop()
        r.set_angle(0)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"エラー: {exc}")
    finally:
        detector.stop()
        if detector.recording_path is not None:
            print(f"録画保存: scp raspi:{detector.recording_path} ~/workspace/pivideos")
        close_gyro()
        if r is not None:
            r.cleanup()
        print("cleanup")


if __name__ == "__main__":
    main()
