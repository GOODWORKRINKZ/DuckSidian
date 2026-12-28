package org.ducksidian.capture;

import org.json.*;
import java.util.*;
import java.io.IOException;

/** Interpret only the assistant's final answer. Never log the prompt or raw response. */
final class Replies {
    static final String[] MINIMAX={"MiniMax-M3","MiniMax-M3.1-Flash","MiniMax-M4","MiniMax-M4-Highspeed"};
    static class Issue extends IOException {
        Issue(String s){super(s);}
    }
    static Issue failure(int http,int code){
        if(code==2057)return new Issue("Для этого запроса нужен ключ подписки M Plan");
        if(code==2061)return new Issue("Тариф не поддерживает эту модель · выбери другую");
        if(code==2022)return new Issue("Модель недоступна · проверь имя и доступ по ключу");
        if(code==1008||code==2053||code==2067||http==402)return new Issue("Проверь баланс API");
        if(code==1004||code==2049||http==401)return new Issue("Ключ не принят · проверь ключ и регион");
        if(code==1001||code==2066)return new Issue("Истекло время ожидания модели · повтори");
        if(code==1026||code==1027)return new Issue("Провайдер отклонил содержимое запроса или ответа");
        if(code==1002||code==1039||code==1045||code==2056||code==2062||http==429)
            return new Issue("Лимит запросов · повтори позже");
        if(http==403)return new Issue("Нет доступа к модели или тарифу");
        if(http==404)return new Issue("Модель или адрес API не найдены");
        if(http==400||code==2013)return new Issue("Проверь модель и поддержку фото");
        if(http>=500||code==2064)return new Issue("Сбой провайдера · повтори позже");
        return new Issue(code!=0?"Ошибка провайдера "+code:"Ошибка API "+http);
    }
    static JSONObject envelope(int http,String raw)throws Issue {
        JSONObject root;
        try{root=new JSONObject(raw);}
        catch(JSONException e){
            if(http!=200)throw failure(http,0);
            throw new Issue("API вернул не JSON · проверь адрес");
        }
        JSONObject status=root.optJSONObject("base_resp");
        int code=status==null?0:status.optInt("status_code",0);
        JSONObject error=root.optJSONObject("error");
        if(code==0 && error!=null)code=error.optInt("code",0);
        if(http!=200 || code!=0)throw failure(http,code);
        if(error!=null)throw new Issue("API отклонил запрос · проверь ключ и модель");
        return root;
    }
    static List<String> models(JSONObject root)throws Issue {
        LinkedHashSet<String> ids=new LinkedHashSet<>();
        JSONArray data=root.optJSONArray("data");
        if(data==null)data=root.optJSONArray("models");
        if(data!=null)for(int i=0;i<data.length();i++){
            JSONObject row=data.optJSONObject(i);
            String id=row==null?data.optString(i,""):row.optString("id",row.optString("name",""));
            if(!"null".equals(id) && id.matches("[a-zA-Z0-9._:/-]{1,90}"))ids.add(id);
        }
        if(ids.isEmpty())throw new Issue("Каталог API пуст · оставлен встроенный список");
        return new ArrayList<>(ids);
    }
    static String field(JSONObject j,String key){
        Object o=j.opt(key);
        if(!(o instanceof String))return "";
        String value=((String)o).trim();
        return value.matches("(?iu)null|unknown|n/a|неизвестно|нет")?"":value;
    }
    static boolean unclear(JSONObject j){
        String label=field(j,"label");
        return "unclear".equalsIgnoreCase(label) ||
            ("read".equalsIgnoreCase(label) && field(j,"model").isEmpty() && field(j,"specs").isEmpty() &&
                field(j,"notes").isEmpty());
    }
    static String parameters(JSONObject j){
        StringJoiner joined=new StringJoiner(" · ");
        String model=field(j,"model"),specs=field(j,"specs"),notes=field(j,"notes");
        if(!model.isEmpty() && !unclear(j))joined.add(model);
        if(!specs.isEmpty())joined.add(specs);
        if(!notes.isEmpty() && !notes.equalsIgnoreCase(model) && !notes.equalsIgnoreCase(specs))joined.add(notes);
        return joined.toString();
    }
    static JSONObject card(JSONObject envelope)throws Issue {
        JSONArray choices=envelope.optJSONArray("choices");
        JSONObject choice=choices==null?null:choices.optJSONObject(0);
        if(choice==null)throw new Issue("API не вернул ответ · проверь модель");
        String finish=choice.optString("finish_reason","");
        if("content_filter".equals(finish))throw new Issue("Провайдер отклонил кадр");
        JSONObject msg=choice.optJSONObject("message");
        if(msg==null)throw new Issue("В ответе нет сообщения · проверь модель");
        Object c=msg.opt("content");
        StringBuilder text=new StringBuilder();
        if(c instanceof JSONArray){
            JSONArray parts=(JSONArray)c;
            for(int i=0;i<parts.length();i++){
                JSONObject p=parts.optJSONObject(i);
                if(p!=null)text.append(p.optString("text",""));
            }
        }else if(c!=null && c!=JSONObject.NULL)text.append(c);
        String s=text.toString().replaceAll("(?is)<think>.*?(</think>|$)","").trim();
        boolean unnamed=false;
        for(int at=s.indexOf('{'),attempts=0;at>=0 && attempts<24;at=s.indexOf('{',at+1),attempts++){
            try{
                Object item=new JSONTokener(s.substring(at)).nextValue();
                if(item instanceof JSONObject){
                    JSONObject j=(JSONObject)item;
                    if(j.opt("name") instanceof String && !j.optString("name").trim().isEmpty())return j;
                    unnamed=true;
                }
            }catch(JSONException ignored){}
        }
        if("length".equals(finish))throw new Issue("Лимит ответа · повтори или выбери другую модель");
        if(s.isEmpty())throw new Issue("Модель вернула пустой ответ · повтори");
        if(unnamed)throw new Issue("Нет названия · добавь подсказку");
        throw new Issue("Ответ без карточки · повтори с подсказкой");
    }
}
