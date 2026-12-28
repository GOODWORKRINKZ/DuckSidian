package org.ducksidian.capture;

import android.content.Context;
import android.graphics.*;
import android.view.*;

/** Keep both handles in the original bitmap's coordinates, even while zooming. */
final class PointView extends View {
    private final Bitmap image;
    private final boolean ruler;
    private final Paint pen=new Paint(Paint.ANTI_ALIAS_FLAG|Paint.FILTER_BITMAP_FLAG);
    private final float density;
    private final int slop;
    private Runnable changed;
    void onChange(Runnable callback){changed=callback;callback.run();}
    private final int[] suggestion;
    private final float[] xs=new float[2],ys=new float[2];
    private float scale,fit,ox,oy,startX,startY,lastX,lastY,span;
    private int dragged=-1;
    private boolean moving,multi;
    int count;

    PointView(Context ctx, Bitmap bitmap, boolean ruler,int[] suggestion){
        super(ctx);this.image=bitmap;this.ruler=ruler;
        this.suggestion=suggestion;
        density=getResources().getDisplayMetrics().density;
        slop=ViewConfiguration.get(ctx).getScaledTouchSlop();
        setBackgroundColor(0xff080811);
    }
    int x(int i){return Math.round(xs[i]);}
    int y(int i){return Math.round(ys[i]);}
    boolean valid(){
        if(count!=2)return false;
        int dx=Math.abs(x(0)-x(1)),dy=Math.abs(y(0)-y(1));
        return ruler?Math.hypot(dx,dy)>=40:dx>=24 && dy>=24;
    }
    void undo(){if(count>0)count--;changed.run();invalidate();}
    @Override protected void onSizeChanged(int w,int h,int ow,int oh){reset();}
    void reset(){
        fit=Math.min(getWidth()/(float)image.getWidth(),getHeight()/(float)image.getHeight());
        scale=fit;ox=(getWidth()-scale*image.getWidth())/2;oy=(getHeight()-scale*image.getHeight())/2;
        invalidate();
    }
    private void constrain(){
        float x=getWidth()*.5f,y=getHeight()*.5f;
        ox=Math.max(x-scale*image.getWidth(),Math.min(x,ox));
        oy=Math.max(y-scale*image.getHeight(),Math.min(y,oy));
        invalidate();
    }
    void zoom(float factor){transform(factor,getWidth()/2f,getHeight()/2f,getWidth()/2f,getHeight()/2f);}
    private void transform(float factor,float x,float y,float nx,float ny){
        if(scale<=0)return;
        float next=Math.min(16*fit,Math.max(fit,scale*factor));
        ox=nx-(x-ox)*next/scale;oy=ny-(y-oy)*next/scale;scale=next;
        constrain();
    }
    private void mark(int i,float x,float y){
        xs[i]=Math.max(0,Math.min(image.getWidth(),(x-ox)/scale));
        ys[i]=Math.max(0,Math.min(image.getHeight(),(y-oy)/scale));
        changed.run();invalidate();
    }
    @Override public boolean onTouchEvent(MotionEvent e){
        if(scale<=0)return true;
        int a=e.getActionMasked();
        float x=e.getX(),y=e.getY();
        if(a==MotionEvent.ACTION_DOWN){
            startX=lastX=x;startY=lastY=y;
            moving=multi=false;dragged=-1;
            double near=28*density;
            for(int i=0;i<count;i++){
                double d=Math.hypot(x-ox-scale*xs[i],y-oy-scale*ys[i]);
                if(d<near){dragged=i;near=d;}
            }
        }else if(a==MotionEvent.ACTION_POINTER_DOWN || (a==MotionEvent.ACTION_MOVE && e.getPointerCount()>=2)){
            float cx=(e.getX(1)+x)/2,cy=(e.getY(1)+y)/2;
            float distance=Math.max(1,(float)Math.hypot(x-e.getX(1),y-e.getY(1)));
            if(multi && span>0 && a==MotionEvent.ACTION_MOVE)transform(distance/span,lastX,lastY,cx,cy);
            multi=true;span=distance;lastX=cx;lastY=cy;
        }else if(a==MotionEvent.ACTION_POINTER_UP){multi=true;span=0;}
        else if(a==MotionEvent.ACTION_MOVE && !multi){
            if(Math.hypot(x-startX,y-startY)>slop)moving=true;
            if(moving){
                if(dragged>=0)mark(dragged,ox+scale*xs[dragged]+x-lastX,oy+scale*ys[dragged]+y-lastY);
                else {ox+=x-lastX;oy+=y-lastY;constrain();}
                lastX=x;lastY=y;
            }
        }else if(a==MotionEvent.ACTION_UP && !moving && !multi && count<2 &&
                x>=ox && y>=oy && x<=ox+scale*image.getWidth() && y<=oy+scale*image.getHeight()){
            int next=count++;
            mark(next,x,y);
        }
        return true;
    }
    @Override protected void onDraw(Canvas canvas){
        pen.setStyle(Paint.Style.FILL);pen.setColor(Color.WHITE);
        canvas.drawBitmap(image,null,new RectF(ox,oy,ox+image.getWidth()*scale,oy+image.getHeight()*scale),pen);
        pen.setStyle(Paint.Style.STROKE);
        if(count==0 && suggestion!=null){
            pen.setColor(0xff84f1de);pen.setStrokeWidth(2*density);
            canvas.drawRect(ox+suggestion[0]*scale,oy+suggestion[1]*scale,
                ox+suggestion[2]*scale,oy+suggestion[3]*scale,pen);
        }
        for(int pass=0;pass<2;pass++){
            pen.setColor(pass==0?0xee14122a:0xff84f1de);
            pen.setStrokeWidth((pass==0?4:1.6f)*density);
            if(count==2){
                float x=ox+xs[0]*scale,y=oy+ys[0]*scale,x2=ox+xs[1]*scale,y2=oy+ys[1]*scale;
                if(ruler)canvas.drawLine(x,y,x2,y2,pen);
                else canvas.drawRect(Math.min(x,x2),Math.min(y,y2),Math.max(x,x2),Math.max(y,y2),pen);
            }
            for(int i=0;i<count;i++){
                float x=ox+scale*xs[i],y=oy+scale*ys[i],r=14*density;
                canvas.drawCircle(x,y,r,pen);
                canvas.drawLine(x-r,y,x+r,y,pen);canvas.drawLine(x,y-r,x,y+r,pen);
            }
        }
    }
}
