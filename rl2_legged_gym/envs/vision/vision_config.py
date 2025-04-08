class depth_config:
    pipeline = 'warp'  # 'warp' , 'gpu', 'cpu' Only warp is supported now
    position = [0.375, 0.032, -0.021]  # front camera TODO
    angle = [0, 15, 0]  # x y z axis (roll pitch yaw)
    update_interval = 5  # 5 works without retraining, 8 worse
    size = (32, 32)  # first height, second width
    horizontal_fov = 87
    buffer_len = 5
    near_clip = 0.1
    far_clip = 3.
    dis_noise = 0.0

    body_id = 1
    debug = False
