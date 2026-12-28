package org.ducksidian.capture;

import android.content.*;
import android.database.*;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import java.io.*;

/** Only grants read handles to completed ZIPs, never the originals or configuration. */
public final class Exports extends ContentProvider {
    static Uri uri(File f) {
        return Uri.parse("content://org.ducksidian.capture.files/"+f.getName());
    }
    private File file(Uri u) {
        String name=u.getLastPathSegment();
        if(name==null || !name.matches("duck-capture-[a-f0-9-]+-[0-9]+\\.zip") || !uri(new File(name)).equals(u))
            throw new SecurityException();
        return new File(getContext().getFilesDir(),"exports/"+name);
    }
    public boolean onCreate(){return true;}
    public String getType(Uri u){return "application/zip";}
    public ParcelFileDescriptor openFile(Uri u,String mode) throws FileNotFoundException {
        if(!"r".equals(mode))throw new SecurityException();
        return ParcelFileDescriptor.open(file(u),ParcelFileDescriptor.MODE_READ_ONLY);
    }
    public Cursor query(Uri u,String[] projection,String s,String[] args,String order) {
        File f=file(u);
        String[] cols=projection!=null?projection:new String[]{OpenableColumns.DISPLAY_NAME,OpenableColumns.SIZE};
        MatrixCursor c=new MatrixCursor(cols);
        MatrixCursor.RowBuilder row=c.newRow();
        for(String col:cols) {
            if(OpenableColumns.DISPLAY_NAME.equals(col))row.add(f.getName());
            else if(OpenableColumns.SIZE.equals(col))row.add(f.length());
            else row.add(null);
        }
        return c;
    }
    public Uri insert(Uri u,ContentValues v){throw new UnsupportedOperationException();}
    public int delete(Uri u,String s,String[] a){throw new UnsupportedOperationException();}
    public int update(Uri u,ContentValues v,String s,String[] a){throw new UnsupportedOperationException();}
}
