import argparse
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import open3d as o3d
from arena_api.system import system

SAVE_KEY = "S"
QUIT_KEY = "Q"
RESET_ORBIT_KEY = "Z"
WINDOW_TITLE = (
    f"TOFEVAL Helios Viewer [{SAVE_KEY}=save, {QUIT_KEY}=quit, "
    f"Shift+LClick=pick XYZ, MMB-drag=orbit cloud, {RESET_ORBIT_KEY}=reset orbit]"
)
DEPTH_RANGE_MM = (0.0, 5000.0)
DEFAULT_ZOOM = 0.05
PICK_PIXEL_RADIUS = 8.0
GLFW_MOUSE_BUTTON_LEFT = 0
GLFW_MOUSE_BUTTON_MIDDLE = 2
GLFW_RELEASE = 0
GLFW_PRESS = 1
GLFW_MOD_SHIFT = 0x0001
ORBIT_RAD_PER_PIXEL = np.deg2rad(0.5)
DEPTH_COLORMAP = np.asarray(
    [
        [0.18995, 0.07176, 0.23217],
        [0.25107, 0.25237, 0.63374],
        [0.27628, 0.47776, 0.90102],
        [0.19956, 0.72140, 0.63187],
        [0.47750, 0.82144, 0.31844],
        [0.90631, 0.78474, 0.23512],
        [0.98705, 0.50578, 0.13725],
        [0.86079, 0.23730, 0.03300],
    ],
    dtype=np.float64,
)


def get_node(nodemap, name):
    return nodemap[name]


def get_node_value(nodemap, name):
    return get_node(nodemap, name).value


def set_node_value(nodemap, name, value, *, required=True):
    try:
        get_node(nodemap, name).value = value
    except Exception as exc:
        if not required:
            return False

        nodemap_name = getattr(nodemap, "_nodemap_type_name", type(nodemap).__name__)
        raise RuntimeError(
            f"Failed to set node {name!r} on {nodemap_name} to {value!r}."
        ) from exc

    return True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Live Open3D point-cloud viewer for a LUCID Helios2 camera."
    )
    parser.add_argument(
        "--save-dir",
        default="captures",
        help="Directory where PLY snapshots are written when you press S.",
    )
    parser.add_argument(
        "--save-prefix",
        default="helios_pointcloud",
        help="Filename prefix for saved PLY snapshots.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Viewer window width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Viewer window height in pixels.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=1.5,
        help="Open3D render point size.",
    )
    parser.add_argument(
        "--buffer-timeout-ms",
        type=int,
        default=500,
        help="Timeout for camera buffer retrieval so the UI stays responsive.",
    )
    return parser.parse_args()


def set_stream_settings(device):
    nodemap = device.tl_stream_nodemap

    # Safe defaults for GigE streaming
    set_node_value(nodemap, "StreamAutoNegotiatePacketSize", True, required=False)
    set_node_value(nodemap, "StreamPacketResendEnable", True, required=False)
    set_node_value(nodemap, "StreamBufferHandlingMode", "NewestOnly", required=False)


def set_camera_settings(device):
    nodemap = device.nodemap

    # Point cloud only: X, Y, Z
    set_node_value(nodemap, "PixelFormat", "Coord3D_ABC16")

    # Software trigger
    set_node_value(nodemap, "TriggerMode", "Off")
    set_node_value(nodemap, "TriggerSelector", "FrameStart")
    set_node_value(nodemap, "TriggerSource", "Software")
    set_node_value(nodemap, "AcquisitionMode", "Continuous")
    set_node_value(nodemap, "TriggerMode", "On")
    
    # Settings    
    set_node_value(nodemap, "Scan3dOperatingMode", "Distance5000mmMultiFreq")    
    set_node_value(nodemap, "Scan3dConfidenceThresholdEnable", False)
    set_node_value(nodemap, "Scan3dSpatialFilterEnable", False)
    set_node_value(nodemap, "TofXyzConversionOffsetZ", -3.0)
    set_node_value(nodemap, "TofXyzConversionOffsetZRaw", -12)
    set_node_value(nodemap, "ExposureTimeSelector", 'Exp350Us')
    
    
    


def execute_command(node):
    if hasattr(node, "execute"):
        node.execute()
    elif hasattr(node, "Execute"):
        node.Execute()
    else:
        raise RuntimeError("This Arena Python build does not expose a command execution method.")


def wait_until_trigger_armed(device, timeout_s=2.0):
    nodemap = device.nodemap

    try:
        armed_node = get_node(nodemap, "TriggerArmed")
    except Exception:
        # Not all cameras expose this node; a short pause is enough.
        time.sleep(0.05)
        return

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if bool(armed_node.value):
            return
        time.sleep(0.001)

    raise TimeoutError("Camera did not arm the software trigger in time.")


def software_trigger(device):
    wait_until_trigger_armed(device)
    execute_command(get_node(device.nodemap, "TriggerSoftware"))


def get_xyz_conversion(device):
    nodemap = device.nodemap

    scale = float(get_node_value(nodemap, "Scan3dCoordinateScale"))

    set_node_value(nodemap, "Scan3dCoordinateSelector", "CoordinateA")
    x_offset = float(get_node_value(nodemap, "Scan3dCoordinateOffset"))

    set_node_value(nodemap, "Scan3dCoordinateSelector", "CoordinateB")
    y_offset = float(get_node_value(nodemap, "Scan3dCoordinateOffset"))

    set_node_value(nodemap, "Scan3dCoordinateSelector", "CoordinateC")
    z_offset = float(get_node_value(nodemap, "Scan3dCoordinateOffset"))

    try:
        z_extra = float(get_node_value(nodemap, "ToFXyzConversionOffsetZ"))
    except Exception:
        z_extra = 3.0

    return scale, x_offset, y_offset, z_offset + z_extra


def decode_points(buffer, conversion):
    if hasattr(buffer, "has_imagedata") and not buffer.has_imagedata:
        raise RuntimeError("Captured buffer does not contain image data.")

    if getattr(buffer, "is_data_larger_than_buffer", False):
        return np.empty((0, 3), dtype=np.float64)

    if getattr(buffer, "is_incomplete", False):
        return np.empty((0, 3), dtype=np.float64)

    height = buffer.height
    width = buffer.width
    bits_per_pixel = buffer.bits_per_pixel
    if bits_per_pixel % 8 != 0:
        raise RuntimeError(f"Unsupported pixel depth: {bits_per_pixel} bits per pixel.")

    bytes_per_pixel = bits_per_pixel // 8
    if bytes_per_pixel != 6:
        raise RuntimeError(
            f"Expected Coord3D_ABC16 payload with 6 bytes per pixel, got {bytes_per_pixel}."
        )

    expected_image_bytes = height * width * bytes_per_pixel
    raw = np.ctypeslib.as_array(buffer.pdata, shape=(expected_image_bytes,)).copy()

    xyz_u16 = raw.view(np.uint16).reshape(height * width, 3).astype(np.float32)
    scale, x_offset, y_offset, z_offset = conversion

    points = np.empty_like(xyz_u16, dtype=np.float32)
    points[:, 0] = xyz_u16[:, 0] * scale + x_offset
    points[:, 1] = xyz_u16[:, 1] * scale + y_offset
    points[:, 2] = xyz_u16[:, 2] * scale + z_offset

    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
    return points[valid].astype(np.float64, copy=False)


def capture_points(device, conversion):
    buffer = None

    try:
        software_trigger(device)
        buffer = device.get_buffer()
        return decode_points(buffer, conversion)
    finally:
        if buffer is not None:
            device.requeue_buffer(buffer)


def colorize_points(points):
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float64)

    z_values = points[:, 2]
    z_near, z_far = DEPTH_RANGE_MM
    if z_far <= z_near:
        return np.full((len(points), 3), 0.85, dtype=np.float64)

    normalized = np.clip((z_values - z_near) / (z_far - z_near), 0.0, 1.0)
    color_steps = np.linspace(0.0, 1.0, len(DEPTH_COLORMAP))
    return np.column_stack(
        [
            np.interp(normalized, color_steps, DEPTH_COLORMAP[:, channel])
            for channel in range(3)
        ]
    )


def build_open3d_cloud(points):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    colors = colorize_points(points)
    if len(colors):
        cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud


def save_points_to_ply(path, points):
    if len(points) == 0:
        raise RuntimeError("There is no valid point cloud data to save.")

    path.parent.mkdir(parents=True, exist_ok=True)
    cloud = build_open3d_cloud(points)
    if not o3d.io.write_point_cloud(str(path), cloud, write_ascii=False):
        raise RuntimeError(f"Open3D failed to write {path}.")


class ViewerState:
    def __init__(self, save_dir, save_prefix, window_width, window_height):
        self.save_dir = Path(save_dir)
        self.save_prefix = save_prefix
        self.window_width = int(window_width)
        self.window_height = int(window_height)
        self.latest_points = np.empty((0, 3), dtype=np.float64)
        self.should_exit = False
        self.mouse_x = 0.0
        self.mouse_y = 0.0
        self.rotation = np.eye(3, dtype=np.float64)
        self.middle_pressed = False

    def set_points(self, points):
        self.latest_points = np.asarray(points, dtype=np.float64)

    def displayed_points(self):
        points = self.latest_points
        if len(points) == 0 or np.array_equal(self.rotation, np.eye(3)):
            return points
        centroid = np.mean(points, axis=0)
        return (points - centroid) @ self.rotation.T + centroid

    @staticmethod
    def _rotation_x(theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

    @staticmethod
    def _rotation_y(theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

    def on_save(self, _vis):
        if len(self.latest_points) == 0:
            print("No valid point cloud available to save yet.")
            return False

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path = self.save_dir / f"{self.save_prefix}_{timestamp}.ply"
        save_points_to_ply(path, self.latest_points)
        print(f"Saved {path}")
        return False

    def on_quit(self, _vis):
        self.should_exit = True
        return False

    def on_reset_orbit(self, _vis):
        if np.array_equal(self.rotation, np.eye(3)):
            return False
        self.rotation = np.eye(3, dtype=np.float64)
        print("Orbit rotation reset.")
        return True

    def on_mouse_move(self, _vis, x, y):
        new_x, new_y = float(x), float(y)
        dx = new_x - self.mouse_x
        dy = new_y - self.mouse_y
        self.mouse_x, self.mouse_y = new_x, new_y

        if self.middle_pressed and (dx or dy):
            angle_y = dx * ORBIT_RAD_PER_PIXEL
            angle_x = dy * ORBIT_RAD_PER_PIXEL
            delta = self._rotation_x(angle_x) @ self._rotation_y(angle_y)
            self.rotation = delta @ self.rotation
        return False

    def on_mouse_button(self, vis, button, action, mods):
        if button == GLFW_MOUSE_BUTTON_MIDDLE:
            if action == GLFW_PRESS:
                self.middle_pressed = True
            elif action == GLFW_RELEASE:
                self.middle_pressed = False
            return False

        if (
            button != GLFW_MOUSE_BUTTON_LEFT
            or action != GLFW_PRESS
            or not (mods & GLFW_MOD_SHIFT)
        ):
            return False

        points = self.latest_points
        if len(points) == 0:
            print("No point cloud available to pick from yet.")
            return False

        # Project the currently-displayed (possibly rotated) cloud so the click
        # lines up with what the user sees, then report the *original* XYZ.
        displayed = self.displayed_points()

        params = vis.get_view_control().convert_to_pinhole_camera_parameters()
        K = np.asarray(params.intrinsic.intrinsic_matrix, dtype=np.float64)
        extrinsic = np.asarray(params.extrinsic, dtype=np.float64)
        R = extrinsic[:3, :3]
        t = extrinsic[:3, 3]
        viewport_w = int(params.intrinsic.width)
        viewport_h = int(params.intrinsic.height)

        cam_points = displayed @ R.T + t
        in_front = cam_points[:, 2] > 1e-6
        if not np.any(in_front):
            print("No visible points in front of the camera.")
            return False

        uvw = cam_points[in_front] @ K.T
        uv = uvw[:, :2] / uvw[:, 2:3]

        # Mouse is in window coords; intrinsic is in framebuffer pixels.
        scale_x = viewport_w / max(self.window_width, 1)
        scale_y = viewport_h / max(self.window_height, 1)
        mx = self.mouse_x * scale_x
        my = self.mouse_y * scale_y

        dist2 = (uv[:, 0] - mx) ** 2 + (uv[:, 1] - my) ** 2
        idx = int(np.argmin(dist2))
        radius_fb = PICK_PIXEL_RADIUS * max(scale_x, scale_y)
        if np.sqrt(dist2[idx]) > radius_fb:
            print(
                f"No point within {PICK_PIXEL_RADIUS:.0f} px of click "
                f"({self.mouse_x:.0f}, {self.mouse_y:.0f})."
            )
            return False

        p = points[np.nonzero(in_front)[0][idx]]
        print(
            f"Picked XYZ: X={p[0]:+8.1f}  Y={p[1]:+8.1f}  Z={p[2]:+8.1f}  (mm)"
        )
        return False


def register_key_callback(vis, key, callback):
    vis.register_key_callback(ord(key.upper()), callback)
    vis.register_key_callback(ord(key.lower()), callback)


def create_visualizer(args, state):
    vis = o3d.visualization.VisualizerWithKeyCallback()
    if not vis.create_window(
        window_name=WINDOW_TITLE,
        width=args.width,
        height=args.height,
    ):
        raise RuntimeError("Failed to create the Open3D viewer window.")

    register_key_callback(vis, SAVE_KEY, state.on_save)
    register_key_callback(vis, QUIT_KEY, state.on_quit)
    register_key_callback(vis, RESET_ORBIT_KEY, state.on_reset_orbit)
    vis.register_mouse_move_callback(state.on_mouse_move)
    vis.register_mouse_button_callback(state.on_mouse_button)

    render_option = vis.get_render_option()
    render_option.background_color = np.asarray([0.04, 0.04, 0.06], dtype=np.float64)
    render_option.point_size = float(args.point_size)
    return vis


def apply_world_view(vis, points):
    view_control = vis.get_view_control()
    view_control.set_lookat(np.mean(points, axis=0))
    # Keep the camera/world convention in image coordinates:
    # +X right, +Y down, +Z forward.
    view_control.set_front(np.asarray([0.0, 0.0, -1.0], dtype=np.float64))
    view_control.set_up(np.asarray([0.0, -1.0, 0.0], dtype=np.float64))
    view_control.set_zoom(DEFAULT_ZOOM)


def run_viewer(device, args):
    state = ViewerState(args.save_dir, args.save_prefix, args.width, args.height)
    vis = create_visualizer(args, state)
    geometry_added = False
    world_view_initialized = False
    cloud = o3d.geometry.PointCloud()
    conversion = get_xyz_conversion(device)

    print(f"Press {SAVE_KEY} to save the current point cloud.")
    print(f"Press {QUIT_KEY} or close the window to exit.")
    print("Shift + Left-click on a point to print its XYZ value.")
    print("Middle-mouse drag to orbit the displayed cloud (originals unchanged).")
    print(f"Press {RESET_ORBIT_KEY} to reset the orbit rotation.")

    device.GET_BUFFER_TIMEOUT_MILLISEC = args.buffer_timeout_ms
    device.start_stream()

    try:
        while not state.should_exit and vis.poll_events():
            try:
                points = capture_points(device, conversion)
            except TimeoutError:
                vis.update_renderer()
                continue

            if len(points) == 0:
                vis.update_renderer()
                continue

            state.set_points(points)
            cloud.points = o3d.utility.Vector3dVector(state.displayed_points())
            cloud.colors = o3d.utility.Vector3dVector(colorize_points(points))

            if not geometry_added:
                vis.add_geometry(cloud)
                geometry_added = True
            vis.update_geometry(cloud)

            if not world_view_initialized:
                vis.reset_view_point(True)
                apply_world_view(vis, points)
                world_view_initialized = True

            vis.update_renderer()
    finally:
        device.stop_stream()
        vis.destroy_window()


def main():
    args = parse_args()

    devices = system.create_device()
    if not devices:
        raise RuntimeError("No LUCID camera found.")

    device = devices[0]

    try:
        set_stream_settings(device)
        set_camera_settings(device)
        run_viewer(device, args)
    finally:
        system.destroy_device(device)


if __name__ == "__main__":
    main()
