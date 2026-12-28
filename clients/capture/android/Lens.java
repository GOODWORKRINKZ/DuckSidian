package org.ducksidian.capture;

import android.content.Context;
import android.graphics.*;
import android.hardware.Camera;
import android.view.*;
import android.widget.*;
import java.util.*;

@SuppressWarnings("deprecation")
final class Lens extends FrameLayout implements TextureView.SurfaceTextureListener {
    interface Listener {
        void status(String message);
        void frame(byte[] data,int w,int h,int angle,boolean reference);
    }
    final Listener sink;
    final TextureView preview;
    private Camera camera;
    private int angle,w,h;
    private byte[] latest;

    Lens(Context c, Listener listener){
        super(c);sink=listener;
        preview=new TextureView(c);
        addView(preview,new LayoutParams(-1,-1,Gravity.CENTER));
        preview.setSurfaceTextureListener(this);
        setBackgroundColor(0xff080811);
    }
    private void resize(){
        if(w==0 || getWidth()==0 || getHeight()==0)return;
        int rw=angle%180==0?w:h,rh=angle%180==0?h:w;
        float scale=Math.min(getWidth()/(float)rw,getHeight()/(float)rh);
        preview.setLayoutParams(new LayoutParams(Math.round(rw*scale),Math.round(rh*scale),Gravity.CENTER));
    }
    protected void onSizeChanged(int x,int y,int ox,int oy){super.onSizeChanged(x,y,ox,oy);resize();}
    public void onSurfaceTextureAvailable(SurfaceTexture t,int x,int y){start();}
    public void onSurfaceTextureSizeChanged(SurfaceTexture t,int x,int y){}
    public boolean onSurfaceTextureDestroyed(SurfaceTexture t){stop();return true;}
    public void onSurfaceTextureUpdated(SurfaceTexture t){}
    void start(){
        if(camera!=null || !preview.isAvailable() || !isAttachedToWindow())return;
        try {
            int id=0;
            Camera.CameraInfo info=new Camera.CameraInfo();
            for(int i=0;i<Camera.getNumberOfCameras();i++){
                Camera.getCameraInfo(i,info);
                if(info.facing==Camera.CameraInfo.CAMERA_FACING_BACK){id=i;break;}
            }
            Camera.getCameraInfo(id,info);
            camera=Camera.open(id);
            angle=(info.orientation+360-90*getDisplay().getRotation())%360;
            camera.setDisplayOrientation(angle);
            Camera.Parameters p=camera.getParameters();
            Camera.Size best=null;
            for(Camera.Size s:p.getSupportedPreviewSizes()){
                if(Math.max(s.width,s.height)>1920 || s.width%2!=0 || s.height%2!=0)continue;
                if(best==null || s.width*s.height>best.width*best.height)best=s;
            }
            if(best==null)best=p.getPreviewSize();
            w=best.width;h=best.height;
            p.setPreviewSize(w,h); p.setPreviewFormat(ImageFormat.NV21);
            List<String> modes=p.getSupportedFocusModes();
            if(modes!=null && modes.contains(Camera.Parameters.FOCUS_MODE_CONTINUOUS_PICTURE))
                p.setFocusMode(Camera.Parameters.FOCUS_MODE_CONTINUOUS_PICTURE);
            camera.setParameters(p);camera.setPreviewTexture(preview.getSurfaceTexture());
            // Recycle preview buffers. A press takes a private copy of the last complete frame.
            camera.setPreviewCallbackWithBuffer((data,source)->{
                if(source!=camera || data==null)return;
                byte[] old=latest;latest=data;
                if(old!=null)source.addCallbackBuffer(old);
            });
            for(int i=0;i<3;i++)camera.addCallbackBuffer(new byte[w*h*3/2]);
            camera.startPreview();resize();sink.status("");
            camera.setErrorCallback((err,c)->{stop();sink.status("Камера занята · нажми ещё раз");});
        } catch(Exception e){stop();sink.status("Камера недоступна · проверь разрешение");}
    }
    void capture(boolean ref){
        if(camera==null)start();
        if(latest==null){sink.status("Камера ещё запускается · нажми ещё раз");return;}
        sink.frame(latest.clone(),w,h,angle,ref);
    }
    void stop(){
        latest=null;
        if(camera!=null){
            try {camera.setPreviewCallbackWithBuffer(null);camera.stopPreview();}catch(RuntimeException ignored){}
            camera.release();camera=null;
        }
    }
}
