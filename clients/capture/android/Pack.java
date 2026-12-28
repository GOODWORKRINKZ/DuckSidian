package org.ducksidian.capture;

import java.io.*;
import java.util.*;
import java.util.zip.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

/** Each part stands alone. Reserve space for both directory records and manifest. */
final class Pack {
    static final int LIMIT=19_000_000;
    static final class Entry {
        final String id,json;
        final File image;
        Entry(String id, String json, File image) {this.id=id;this.json=json;this.image=image;}
    }

    static List<File> write(File dir, String target, List<Entry> all) throws IOException {
        if(!target.matches("[А-ЯЁ]{1,2}[1-9][0-9]{0,6}(-[A-Z][0-9]{1,2})?") || all.isEmpty())
            throw new IOException("Проверь код и список");
        List<File> parts=new ArrayList<>();
        String name="duck-capture-"+UUID.randomUUID().toString().substring(0,10)+"-";
        int pos=0;
        while(pos<all.size()) {
            int start=pos;
            long total=0;
            StringJoiner rows=new StringJoiner(",");
            while(pos<all.size() && pos-start<25) {
                Entry e=all.get(pos);
                if(!e.id.matches("[a-f0-9]{32}") || e.image.length()<1 || e.image.length()>2_000_000)
                    throw new IOException("Проверь фото №"+(pos+1));
                if(total+e.image.length()>LIMIT-160000) break;
                total+=e.image.length();
                rows.add(e.json);
                pos++;
            }
            String manifest="{\"format\":\"duck-capture/1\",\"target\":\""+target+"\",\"items\":["+rows+"]}";
            byte[] meta=manifest.getBytes(StandardCharsets.UTF_8);
            if(meta.length>128000) throw new IOException("Слишком длинные подписи");
            File out=new File(dir,name+(parts.size()+1)+".zip");
            File staging=new File(dir,out.getName()+".tmp");
            try(ZipOutputStream zip=new ZipOutputStream(new BufferedOutputStream(new FileOutputStream(staging)))) {
                put(zip,"manifest.json",meta);
                for(int i=start;i<pos;i++) {
                    Entry e=all.get(i);
                    put(zip,e.id+".jpg",Files.readAllBytes(e.image.toPath()));
                }
            }
            if(staging.length()>LIMIT || !staging.renameTo(out)) throw new IOException("Ошибка сохранения ZIP");
            parts.add(out);
        }
        return parts;
    }

    private static void put(ZipOutputStream zip,String name,byte[] data) throws IOException {
        ZipEntry z=new ZipEntry(name);
        CRC32 crc=new CRC32();
        crc.update(data);
        z.setMethod(ZipEntry.STORED);
        z.setSize(data.length);
        z.setCrc(crc.getValue());
        zip.putNextEntry(z);
        zip.write(data);
        zip.closeEntry();
    }
}
