"""Start camera of the web viewer (framework.play --web --web-camera).

No `from __future__ import annotations` here: mujoco.studio's @messages.handler reads the event type from the
handler's (evaluated) annotation."""
import mujoco
from mujoco.studio import messages, plugin, ux

WEB_CAMERAS = ("overview", "topdown", "wrist", "free")


class StartCamera(plugin.ViewerPlugin):
    """Viewer-side plugin: on the first model the viewer loads, switch its camera to the named scene camera
    (mjCAMERA_FIXED + fixedcamid through ux.set_camera, which also sets the ux camera index streamed to the browser;
    the camera change starts a new client-camera generation, so the browser adopts it).

    Applied once: a later model (a new scene, `r`) does not touch the camera (Viewer.load_model keeps it), so the
    chosen camera stays, and a camera the user picked or moved in the browser is not forced back."""

    def __init__(self, name: str):
        self.name, self.applied, self.camid = name, False, -1

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        cam = self.viewer.camera
        if self.applied and not (cam.type == int(mujoco.mjtCamera.mjCAMERA_FIXED)
                                 and cam.fixedcamid >= event.model.ncam):
            return
        self.applied = True
        cid = mujoco.mj_name2id(event.model, mujoco.mjtObj.mjOBJ_CAMERA, self.name)
        if cid < 0:                                  # not in this model: the default free camera
            mujoco.mjv_defaultFreeCamera(event.model, cam)
            self.viewer.camera_index = ux.TUMBLE_CAMERA_IDX
            return
        self.camid = cid
        self.viewer.camera_index = ux.set_camera(event.model, cam, cid)
