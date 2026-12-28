package org.ducksidian.capture;

import java.util.*;
import java.io.*;
import java.nio.file.Files;
import java.awt.image.BufferedImage;
import javax.imageio.ImageIO;

/** Run on a desktop JDK. Exercises the exact Android cropper and ZIP writer. */
public class CaptureTest {
    static void check(boolean yes){if(!yes)throw new AssertionError();}
    public static void main(String[] args)throws Exception{
        File dir=new File(args[0]);dir.mkdirs();
        int w=720,h=1280;
        int[] ref=new int[w*h];
        Arrays.fill(ref,0xffded8cb);
        for(int y=100;y<h-100;y++)for(int x=20;x<64;x++)ref[y*w+x]=y%10==0?0xff141414:0xffe6af4c;
        int[] photo=ref.clone();
        check(!new Cutout(photo,w,h,ref,true).found);
        for(int y=420;y<730;y++)for(int x=250;x<456;x++)photo[y*w+x]=0xff28404f;
        for(int y=500;y<508;y++)for(int x=455;x<590;x++)photo[y*w+x]=0xff141414;
        Cutout c=new Cutout(photo,w,h,ref,true);
        check(c.found && c.left>64 && c.top<420 && c.bottom>730 && c.right>590);
        check(c.pixels[c.top*w+c.left]==0xffffffff && c.pixels[506*w+582]==0xff141414);
        check(Arrays.equals(photo,new Cutout(photo,w,h,ref,false).pixels));
        check(Cutout.available);
        // A ruler shifts by a few pixels, exposure changes and a hand enters at the side.
        int[] changed=ref.clone();
        for(int i=0;i<changed.length;i++)changed[i]-=0x242424;
        for(int y=100;y<h-100;y++)for(int x=20;x<68;x++)
            changed[y*w+x]=y%10==2?0xff141414:0xffe6af4c;
        for(int y=230;y<640;y++)for(int x=615;x<w;x++)changed[y*w+x]=0xff452421;
        check(!new Cutout(changed,w,h,ref,true).found);
        for(int y=610;y<666;y++)for(int x=305;x<400;x++)changed[y*w+x]=0xff231b58;
        Cutout small=new Cutout(changed,w,h,ref,true);
        check(small.found && small.left>240 && small.left<305 && small.right>400 && small.right<480);
        check(small.top>570 && small.top<610 && small.bottom>666 && small.bottom<720);
        Cutout noTable=new Cutout(photo,w,h,null,false);
        check(noTable.found && noTable.left>64 && noTable.right>585);
        int[] flat=new int[w*h];
        Arrays.fill(flat,0xff111111);
        check(!new Cutout(flat,w,h,null,false).found);
        int[] pale=ref.clone();
        for(int y=450;y<800;y++)for(int x=225;x<485;x++)pale[y*w+x]=0xffc7c1b4;
        check(new Cutout(pale,w,h,ref,true).found);
        // Pale enclosure on a similar table, high-contrast residue near the middle
        // and a printed tag far from it. Never measure just the residue.
        int[] box=ref.clone();
        for(int y=310;y<986;y++)for(int x=184;x<550;x++)
            box[y*w+x]=y<316||y>=980||x<190||x>=544?0xffb3ab98:0xffe6decd;
        for(int y=559;y<688;y++)for(int x=342;x<358;x++)box[y*w+x]=0xff8a8177;
        for(int y=786;y<953;y++)for(int x=216;x<322;x++){
            boolean border=y==786||y==952||x==216||x==321;
            boolean ink=x>223 && x<311 && y>796 && y<943 && ((x%13<3 && y%9>1) || (x<246&&y%7<3));
            box[y*w+x]=border||ink?0xff474747:0xfff0f0ef;
        }
        for(int[] background:new int[][]{null,ref}){
            Cutout device=new Cutout(box,w,h,background,true);
            check(device.found && device.left<184 && device.right>550 && device.top<310 && device.bottom>986);
            check(Math.abs(device.objectWidth-366)<20 && Math.abs(device.objectHeight-676)<20);
            check(device.pixels[722*w+365]==box[722*w+365]);
            check(Cutout.detail(box,w,h,new int[]{device.left,device.top,device.right,device.bottom})!=null);
        }
        int[] residue=ref.clone();
        for(int y=559;y<688;y++)for(int x=342;x<358;x++)residue[y*w+x]=0xff8a8177;
        Cutout uncertain=new Cutout(residue,w,h,ref,true);
        check(!uncertain.found && uncertain.left==0 && uncertain.right==w && uncertain.objectHeight==0);
        BufferedImage im=new BufferedImage(c.right-c.left,c.bottom-c.top,BufferedImage.TYPE_INT_RGB);
        im.setRGB(0,0,im.getWidth(),im.getHeight(),c.pixels,c.top*w+c.left,w);
        File f=new File(dir,"test.jpg");ImageIO.write(im,"jpg",f);
        List<Pack.Entry> rows=new ArrayList<>();
        for(int i=1;i<=53;i++){
            String id=String.format("%032x",i);
            rows.add(new Pack.Entry(id,"{\"id\":\""+id+"\",\"name\":\"Плата "+i+
                "\",\"category\":\"Платы\",\"kind\":\"item\",\"qty\":1,\"notes\":\"По фото ≈ 50×23 мм\"}",f));
        }
        List<File> files=Pack.write(dir,"Б1",rows);
        check(files.size()==3);
        for(File part:files)System.out.println(part.getName());
        File large=new File(dir,"large.bin");Files.write(large.toPath(),new byte[1_990_000]);
        List<Pack.Entry> stress=new ArrayList<>();
        for(int i=0;i<20;i++)stress.add(new Pack.Entry(rows.get(i).id,rows.get(i).json,large));
        List<File> pieces=Pack.write(dir,"Б1",stress);
        check(pieces.size()==3);
        for(File file:pieces)check(file.length()<=19_000_000);
    }
}
