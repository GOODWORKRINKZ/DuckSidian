package org.ducksidian.capture;

import java.util.List;
import java.util.ArrayList;
import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;

/** Foreground from a fixed camera. Keep the original frame when uncertain. */
final class Cutout {
    final int left, top, right, bottom, objectWidth, objectHeight;
    final boolean found;
    final int[] pixels;

    Cutout(int[] src, int w, int h, int[] ref, boolean clean) {
        pixels = src.clone();
        int step = Math.max(2, Math.max(w, h) / 400);
        int cols = w / step, rows = h / step, count = rows * cols;
        byte[] score = new byte[count], luma = new byte[count];
        int[] histogram = new int[256];
        boolean calibrated = ref != null && ref.length == src.length;
        int bg = corners(src,w,h);
        int[] shift=calibrated?shifts(src,ref):new int[3];
        for (int i=0; i<count; i++) {
            int p = i/cols*step*w + i%cols*step;
            int total=0,brightness=0;
            for (int dy=0;dy<step;dy++) for(int dx=0;dx<step;dx++) {
                int k=p+dy*w+dx;
                int color=src[k];
                brightness+=((color>>16)&255)*3+((color>>8)&255)*6+(color&255);
                total+=diff(src[k],calibrated?ref[k]:bg,shift);
            }
            int value=Math.min(255,total/(step*step));
            luma[i]=(byte)(brightness/(step*step*10));
            score[i]=(byte)value;histogram[value]++;
        }
        int noise=0, sum=0;
        while(noise<255 && (sum+=histogram[noise])<count/3) noise++;
        int threshold=Math.max(calibrated?22:42,noise*2+12);
        boolean[] keep=null;
        if(noise<50 && threshold<255)try{keep=detect(score,cols,rows,threshold);}
        catch(LinkageError|RuntimeException ignored){/* Keep original when detection fails. */}
        int x0=cols,y0=rows,x1=-1,y1=-1,area=0;
        if(keep!=null)for(int i=0;i<count;i++)if(keep[i]){
            area++;
            x0=Math.min(x0,i%cols); x1=Math.max(x1,i%cols);
            y0=Math.min(y0,i/cols); y1=Math.max(y1,i/cols);
        }
        Rect outer=null;
        if(available)try{outer=housing(luma,score,cols,rows,calibrated,noise);}
        catch(RuntimeException|LinkageError ignored){}
        int extent=(x1+1-x0)*(y1+1-y0);
        boolean rim=false;
        if(outer!=null){
            int endX=outer.x+outer.width,endY=outer.y+outer.height;
            int common=Math.max(0,Math.min(x1+1,endX)-Math.max(x0,outer.x))*
                    Math.max(0,Math.min(y1+1,endY)-Math.max(y0,outer.y));
            // Preserve a solid, larger foreground with attached wires. Prefer a
            // complete housing when the mask is a fragment or spills onto the desk.
            boolean fragment=area<14 || extent<outer.area()*.83 || area<outer.area()*.25;
            boolean spill=(extent>=outer.area()*2.5 ||
                           (x1+1-x0>outer.width*1.12 && y1+1-y0>outer.height*1.10)) && common>outer.area()*.8;
            boolean matches=common>outer.area()*.82 && extent<outer.area()*1.25;
            if(fragment || spill || matches){
                x0=outer.x;y0=outer.y;x1=endX-1;y1=endY-1;
                area=outer.width*outer.height;rim=true;extent=area;
            }
        }
        // Never export a sliver of dirt as an entire item with dimensions.
        boolean tiny=extent<count*.008 && (area<extent*.52 || Math.min(x1-x0+1,y1-y0+1)<Math.min(cols,rows)*.055);
        found=area>=14 && !tiny && area<count*.78 && (rim || noise<50) && extent<.86*count;
        objectWidth=found?(x1+1-x0)*step:0;
        objectHeight=found?(y1+1-y0)*step:0;
        int pad=Math.max(18,Math.max(objectWidth,objectHeight)/(rim?32:12));
        left=found?Math.max(0,x0*step-pad):0;
        top=found?Math.max(0,y0*step-pad):0;
        right=found?Math.min(w,(x1+1)*step+pad):w;
        bottom=found?Math.min(h,(y1+1)*step+pad):h;
        if(!found || !clean || !calibrated) return;
        // Preserve the entire interior, including pale plastic and tiny legends.
        // Only brighten stable desk pixels outside a safety margin.
        int safe=step*2;
        for(int y=top;y<bottom;y++) for(int x=left;x<right;x++) {
            if(x>=x0*step-safe && x<(x1+1)*step+safe && y>=y0*step-safe && y<(y1+1)*step+safe)continue;
            int p=y*w+x;
            if(diff(src[p],ref[p],shift)<threshold+8)pixels[p]=0xffffffff;
        }
    }

    // Estimate a per-channel exposure change from a sparse sample of the table.
    private static int[] shifts(int[] src,int[] ref){
        int[][] hist=new int[3][511];
        int n=0;
        for(int p=0;p<src.length;p+=53){
            for(int i=0;i<3;i++)
                hist[i][255+((src[p]>>(8*i))&255)-((ref[p]>>(8*i))&255)]++;
            n++;
        }
        int[] shift=new int[3];
        for(int i=0;i<3;i++){
            int v=0,total=0;
            while(v<510 && (total+=hist[i][v])<(n+1)/2)v++;
            shift[i]=Math.max(-64,Math.min(64,v-255));
        }
        return shift;
    }
    private static int diff(int a,int b,int[] s){
        return Math.max(Math.abs((a&255)-(b&255)-s[0]),Math.max(
            Math.abs(((a>>8)&255)-((b>>8)&255)-s[1]),
            Math.abs(((a>>16)&255)-((b>>16)&255)-s[2])));
    }
    private static boolean load(){
        try{
            if("Dalvik".equals(System.getProperty("java.vm.name")) || "Android Runtime".equals(System.getProperty("java.runtime.name"))){
                System.loadLibrary("c++_shared");
                System.loadLibrary("opencv_java4");
            }else System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
            return true;
        }catch(LinkageError|RuntimeException e){return false;}
    }
    static final boolean available=load();

    // Close gaps left by lettering or specular highlights, then prefer a central
    // component over large edge distractors. Do not merge unrelated distant blobs.
    static boolean[] detect(byte[] score,int cols,int rows,int threshold){
        if(!available)return null;
        Mat gray=new Mat(rows,cols,CvType.CV_8UC1),mask=new Mat(),edges=new Mat();
        Mat labels=new Mat(),stats=new Mat(),centers=new Mat();
        Mat kernel=Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE,new Size(5,5));
        try{
            gray.put(0,0,score);
            Imgproc.threshold(gray,mask,threshold-1,255,Imgproc.THRESH_BINARY);
            Imgproc.GaussianBlur(gray,gray,new Size(3,3),0);
            Imgproc.Canny(gray,edges,threshold,threshold*2.2);
            Core.bitwise_or(mask,edges,mask);
            Imgproc.morphologyEx(mask,mask,Imgproc.MORPH_CLOSE,kernel);
            int n=Imgproc.connectedComponentsWithStats(mask,labels,stats,centers,8,CvType.CV_32S);
            if(n<=1)return null;
            int[] box=new int[n*5];
            stats.get(0,0,box);
            int best=0;
            double top=0;
            int min=Math.max(9,cols*rows/9500);
            for(int i=1;i<n;i++){
                int k=i*5,x=box[k],y=box[k+1],w=box[k+2],h=box[k+3],area=box[k+4];
                if(area<min || w*h>cols*rows*.86)continue;
                double dx=(x+w*.5)/cols-.5,dy=(y+h*.5)/rows-.5;
                if(Math.abs(dx)>.39 || Math.abs(dy)>.39)continue;
                double rank=Math.sqrt(area)/(1+32*(dx*dx+dy*dy));
                if(x==0 || y==0 || x+w==cols || y+h==rows)rank*=.25;
                if(rank>top){top=rank;best=i;}
            }
            if(best==0)return null;
            int p=best*5;
            int gap=Math.max(4,Math.min(Math.min(cols,rows)/12,
                    Math.max(box[p+2],box[p+3])/5));
            boolean[] use=new boolean[n];
            use[best]=true;
            for(int i=1;i<n;i++){
                int k=i*5;
                if(i==best || box[k+4]<4 || box[k+4]>box[p+4]*2)continue;
                int dx=Math.max(box[k]-box[p]-box[p+2],box[p]-box[k]-box[k+2]);
                int dy=Math.max(box[k+1]-box[p+1]-box[p+3],box[p+1]-box[k+1]-box[k+3]);
                if(Math.max(dx,dy)<=gap)use[i]=true;
            }
            int[] ids=new int[cols*rows];
            labels.get(0,0,ids);
            boolean[] keep=new boolean[ids.length];
            for(int i=0;i<ids.length;i++)keep[i]=use[ids[i]];
            return keep;
        }finally{
            kernel.release();gray.release();mask.release();edges.release();
            labels.release();stats.release();centers.release();
        }
    }
    // A light plastic case on a light desk may disappear from the difference
    // mask except for scuffs and lettering. Look for its enclosing rim in the
    // actual photograph independently, before deciding how much to crop.
    private static Rect housing(byte[] luma,byte[] score,int cols,int rows,boolean calibrated,int noise){
        if(!available)return null;
        Mat gray=new Mat(rows,cols,CvType.CV_8UC1),edge=new Mat(),closed=new Mat(),hierarchy=new Mat();
        Mat kernel=Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE,new Size(3,3));
        List<MatOfPoint> candidates=new ArrayList<>();
        Rect best=null;
        double bestRank=0;
        try{
            gray.put(0,0,luma);
            Imgproc.GaussianBlur(gray,gray,new Size(3,3),0);
            for(double lo:new double[]{24,15,32,8}){
                Imgproc.Canny(gray,edge,lo,lo*2.35);
                Imgproc.morphologyEx(edge,closed,Imgproc.MORPH_CLOSE,kernel);
                Imgproc.findContours(closed,candidates,hierarchy,Imgproc.RETR_LIST,Imgproc.CHAIN_APPROX_SIMPLE);
                for(MatOfPoint contour:candidates){
                    Rect r=Imgproc.boundingRect(contour);
                    double fraction=r.area()/(cols*rows);
                    if(fraction<.022 || fraction>.78 || r.x<2 || r.y<2 ||
                       r.x+r.width>=cols-2 || r.y+r.height>=rows-2 ||
                       r.width<cols*.10 || r.height<rows*.10)continue;
                    double dx=(r.x+r.width*.5)/cols-.5,dy=(r.y+r.height*.5)/rows-.5;
                    if(Math.abs(dx)>.22 || Math.abs(dy)>.22)continue;
                    double fill=Imgproc.contourArea(contour)/r.area();
                    if(fill<.77)continue;
                    // Require evidence of change when a reference is available,
                    // to ignore a fixed rectangular mat or an empty work area.
                    if(calibrated){
                        int changed=0,limit=Math.max(9,noise+6);
                        for(int y=r.y;y<r.y+r.height;y++)for(int x=r.x;x<r.x+r.width;x++)
                            if((score[y*cols+x]&255)>limit)changed++;
                        if(changed<r.area()*.045)continue;
                    }
                    double rank=fill*fill*Math.sqrt(fraction)/(1+5*(dx*dx+dy*dy));
                    if(rank>bestRank){best=r;bestRank=rank;}
                }
                for(MatOfPoint contour:candidates)contour.release();
                candidates.clear();
            }
            return best;
        }finally{
            for(MatOfPoint contour:candidates)contour.release();
            gray.release();edge.release();closed.release();hierarchy.release();kernel.release();
        }
    }
    // Inspect the unmodified pixels for a smaller high-detail printed label.
    // The recognition crop is never used for inventory photos or measurements.
    static final class Label {
        final int width,height;
        final int[] pixels;
        Label(Mat mat){
            width=mat.cols();height=mat.rows();
            byte[] data=new byte[width*height];mat.get(0,0,data);
            pixels=new int[data.length];
            for(int i=0;i<data.length;i++)pixels[i]=0xff000000|(data[i]&255)*0x10101;
        }
    }
    static Label detail(int[] src,int w,int h,int[] box){
        if(!available || box==null)return null;
        int x0=box[0],y0=box[1],cw=box[2]-x0,ch=box[3]-y0;
        if(cw<100 || ch<100 || x0<0 || y0<0 || box[2]>w || box[3]>h)return null;
        byte[] luma=new byte[cw*ch];
        for(int y=0;y<ch;y++)for(int x=0;x<cw;x++){
            int p=src[(y+y0)*w+x+x0];
            luma[y*cw+x]=(byte)((((p>>16)&255)*3+((p>>8)&255)*6+(p&255))/10);
        }
        Mat gray=new Mat(ch,cw,CvType.CV_8UC1),soft=new Mat(),edges=new Mat(),ink=new Mat();
        Mat closed=new Mat(),hierarchy=new Mat(),oriented=new Mat(),big=new Mat(),blur=new Mat();
        Mat kernel=Imgproc.getStructuringElement(Imgproc.MORPH_RECT,new Size(5,5));
        List<MatOfPoint> candidates=new ArrayList<>();
        try{
            gray.put(0,0,luma);
            Imgproc.GaussianBlur(gray,soft,new Size(3,3),0);
            Imgproc.Canny(soft,ink,40,90);
            Rect best=null;
            double rank=0;
            for(int low:new int[]{15,27,9}){
                Imgproc.Canny(soft,edges,low,low*2.5);
                Imgproc.morphologyEx(edges,closed,Imgproc.MORPH_CLOSE,kernel);
                Imgproc.findContours(closed,candidates,hierarchy,Imgproc.RETR_LIST,Imgproc.CHAIN_APPROX_SIMPLE);
                for(MatOfPoint c:candidates){
                    Rect r=Imgproc.boundingRect(c);
                    if(Math.min(r.width,r.height)<40 || r.area()<cw*ch*.008 || r.area()>cw*ch*.58 ||
                       r.x==0 || r.y==0 || r.x+r.width>=cw || r.y+r.height>=ch)continue;
                    double fill=Imgproc.contourArea(c)/r.area();
                    if(fill<.22)continue;
                    Mat inner=ink.submat(new Rect(r.x+5,r.y+5,r.width-10,r.height-10));
                    int strokes=Core.countNonZero(inner);inner.release();
                    double density=strokes/r.area();
                    if(density<.082 || strokes<240)continue;
                    double value=Math.sqrt(fill*strokes)*Math.pow(Math.min(.28,density),2);
                    if(value>rank){rank=value;best=r;}
                }
                for(MatOfPoint c:candidates)c.release();
                candidates.clear();
            }
            if(best==null)return null;
            int extra=Math.max(9,Math.min(best.width,best.height)/8);
            int l=Math.max(0,best.x-extra),t=Math.max(0,best.y-extra);
            Mat patch=gray.submat(t,Math.min(ch,best.y+best.height+extra),l,Math.min(cw,best.x+best.width+extra));
            try{
                if(patch.rows()>patch.cols()*1.2)Core.rotate(patch,oriented,Core.ROTATE_90_COUNTERCLOCKWISE);
                else patch.copyTo(oriented);
            }finally{patch.release();}
            double factor=Math.min(4,960.0/Math.max(oriented.cols(),oriented.rows()));
            Imgproc.resize(oriented,big,new Size(),factor,factor,Imgproc.INTER_CUBIC);
            Imgproc.GaussianBlur(big,blur,new Size(),2);
            Core.addWeighted(big,1.8,blur,-.8,0,big);
            return new Label(big);
        }finally{
            for(MatOfPoint c:candidates)c.release();
            gray.release();soft.release();edges.release();ink.release();kernel.release();
            closed.release();hierarchy.release();oriented.release();big.release();blur.release();
        }
    }
    private static int corners(int[] p,int w,int h) {
        int r=0,g=0,b=0;
        for(int i:new int[]{0,w-1,w*(h-1),w*h-1}) {
            r+=(p[i]>>16)&255; g+=(p[i]>>8)&255;b+=p[i]&255;
        }
        return 0xff000000|(r/4<<16)|(g/4<<8)|b/4;
    }
}
