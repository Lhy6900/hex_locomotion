class depth_config:
    pipeline = 'warp'  # 'warp' , 'gpu', 'cpu' Only warp is supported now
    position = [-0.04, 0, 0.35]  # front camera
    angle = [0, 0, 180]  # x y z axis (roll pitch yaw)
    update_interval = 5  # 5 works without retraining, 8 worse
    size = (60, 40)  # first width, second height
    horizontal_fov = 87
    buffer_len = 1
    near_clip = 0.1
    far_clip = 3.
    dis_noise = 0.0

    body_id = 14
    debug = False