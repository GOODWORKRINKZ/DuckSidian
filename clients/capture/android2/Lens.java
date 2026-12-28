package org.ducksidian.capture2;

import android.content.Context;
import android.graphics.Rect;
import android.graphics.SurfaceTexture;
import android.hardware.Camera;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.TextureView;
import android.widget.FrameLayout;
import java.util.Collections;
import java.util.List;

/** Full-size photos. A preview frame is too coarse to read the marking on a small module. */
@SuppressWarnings("deprecation")
final class Lens extends FrameLayout implements TextureView.SurfaceTextureListener {
    interface Listener {
        void status(String message);
    }

    interface Picture {
        /** null when the camera has failed. */
        void taken(byte[] jpeg);
    }

    private static final int LONGEST = 4200;
    private final Listener sink;
    private final TextureView preview;
    private Camera camera;
    private boolean ready;
    private int angle, width, height;

    Lens(Context context, Listener listener) {
        super(context);
        sink = listener;
        preview = new TextureView(context);
        addView(preview, new LayoutParams(-1, -1, Gravity.CENTER));
        preview.setSurfaceTextureListener(this);
        setBackgroundColor(0xff080811);
    }

    private void resize() {
        if (width == 0 || getWidth() == 0 || getHeight() == 0) return;
        int w = angle % 180 == 0 ? width : height, h = angle % 180 == 0 ? height : width;
        float scale = Math.min(getWidth() / (float) w, getHeight() / (float) h);
        preview.setLayoutParams(new LayoutParams(Math.round(w * scale), Math.round(h * scale), Gravity.CENTER));
    }

    @Override
    protected void onSizeChanged(int w, int h, int oldW, int oldH) {
        super.onSizeChanged(w, h, oldW, oldH);
        post(this::resize);
    }

    public void onSurfaceTextureAvailable(SurfaceTexture texture, int w, int h) {
        start();
    }

    public void onSurfaceTextureSizeChanged(SurfaceTexture texture, int w, int h) {
    }

    public boolean onSurfaceTextureDestroyed(SurfaceTexture texture) {
        stop();
        return true;
    }

    public void onSurfaceTextureUpdated(SurfaceTexture texture) {
    }

    private static Camera.Size largest(List<Camera.Size> sizes, int longest, double ratio) {
        Camera.Size best = null;
        for (Camera.Size size : sizes) {
            if (Math.max(size.width, size.height) > longest) continue;
            if (ratio > 0 && Math.abs(size.width / (double) size.height - ratio) > .03) continue;
            if (best == null || size.width * size.height > best.width * best.height) best = size;
        }
        return best;
    }

    void start() {
        if (camera != null || !preview.isAvailable() || !isAttachedToWindow()) return;
        try {
            int id = 0;
            Camera.CameraInfo info = new Camera.CameraInfo();
            for (int i = 0; i < Camera.getNumberOfCameras(); i++) {
                Camera.getCameraInfo(i, info);
                if (info.facing == Camera.CameraInfo.CAMERA_FACING_BACK) {
                    id = i;
                    break;
                }
            }
            Camera.getCameraInfo(id, info);
            camera = Camera.open(id);
            angle = (info.orientation + 360 - 90 * getDisplay().getRotation()) % 360;
            camera.setDisplayOrientation(angle);
            Camera.Parameters p = camera.getParameters();
            Camera.Size photo = largest(p.getSupportedPictureSizes(), LONGEST, 0);
            if (photo == null) photo = p.getPictureSize();
            Camera.Size view = largest(p.getSupportedPreviewSizes(), 1920, photo.width / (double) photo.height);
            if (view == null) view = largest(p.getSupportedPreviewSizes(), 1920, 0);
            if (view == null) view = p.getPreviewSize();
            width = view.width;
            height = view.height;
            p.setPictureSize(photo.width, photo.height);
            p.setPreviewSize(width, height);
            p.setJpegQuality(90);
            p.setRotation(angle);
            continuous(p);
            camera.setParameters(p);
            // The shutter sound would get into the recording.
            if (info.canDisableShutterSound) camera.enableShutterSound(false);
            camera.setPreviewTexture(preview.getSurfaceTexture());
            camera.setErrorCallback((error, source) -> {
                stop();
                sink.status("Камера занята другим приложением");
            });
            camera.startPreview();
            ready = true;
            resize();
            sink.status("");
        } catch (Exception e) {
            stop();
            sink.status("Камера недоступна. Проверь разрешение в настройках телефона.");
        }
    }

    private static void continuous(Camera.Parameters p) {
        List<String> modes = p.getSupportedFocusModes();
        if (modes != null && modes.contains(Camera.Parameters.FOCUS_MODE_CONTINUOUS_PICTURE)) {
            p.setFocusMode(Camera.Parameters.FOCUS_MODE_CONTINUOUS_PICTURE);
        }
    }

    boolean ready() {
        if (camera == null) start();
        return camera != null && ready;
    }

    void shoot(Picture result) {
        if (!ready()) {
            result.taken(null);
            return;
        }
        ready = false;
        try {
            camera.takePicture(null, null, (data, source) -> {
                if (source != camera) {
                    result.taken(data);
                    return;
                }
                try {
                    // A tap holds the focus for one photo only. The next thing has another height.
                    Camera.Parameters p = source.getParameters();
                    if (!Camera.Parameters.FOCUS_MODE_CONTINUOUS_PICTURE.equals(p.getFocusMode())) {
                        continuous(p);
                        source.setParameters(p);
                    }
                    source.startPreview();
                    ready = true;
                } catch (RuntimeException e) {
                    stop();
                }
                result.taken(data);
            });
        } catch (RuntimeException e) {
            stop();
            start();
            result.taken(null);
        }
    }

    /** Tap to focus on a small part. */
    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (event.getActionMasked() == MotionEvent.ACTION_UP && camera != null && ready) {
            try {
                Camera.Parameters p = camera.getParameters();
                List<String> modes = p.getSupportedFocusModes();
                if (modes != null && modes.contains(Camera.Parameters.FOCUS_MODE_AUTO)) {
                    if (p.getMaxNumFocusAreas() > 0) {
                        float x = (event.getX() - preview.getLeft()) / Math.max(1, preview.getWidth());
                        float y = (event.getY() - preview.getTop()) / Math.max(1, preview.getHeight());
                        // From the turned preview back to the sensor.
                        float sx = angle == 90 ? y : angle == 270 ? 1 - y : angle == 180 ? 1 - x : x;
                        float sy = angle == 90 ? 1 - x : angle == 270 ? x : angle == 180 ? 1 - y : y;
                        int cx = clamp(Math.round(sx * 2000 - 1000)), cy = clamp(Math.round(sy * 2000 - 1000));
                        p.setFocusAreas(Collections.singletonList(
                            new Camera.Area(new Rect(cx - 120, cy - 120, cx + 120, cy + 120), 1000)));
                    }
                    p.setFocusMode(Camera.Parameters.FOCUS_MODE_AUTO);
                    camera.cancelAutoFocus();
                    camera.setParameters(p);
                    camera.autoFocus((sharp, source) -> sink.status(sharp ? "" : "Не навёлся. Подними телефон чуть выше."));
                }
            } catch (RuntimeException ignored) {
                // Focus is a convenience. The photo is still possible.
            }
        }
        return true;
    }

    private static int clamp(int v) {
        return Math.max(-880, Math.min(880, v));
    }

    void stop() {
        ready = false;
        if (camera == null) return;
        Camera old = camera;
        camera = null;
        try {
            old.stopPreview();
        } catch (RuntimeException ignored) {
            // Already stopped.
        }
        old.release();
    }
}
