import httpx
import json

import pandas as pd

from skyfield.api import load
from openai import OpenAI


class GettingRealDataSet:
    def __init__(self):
        pass
        
    def main(self):
        # WEATHER_RATE = GettingWeatherRate()
        # WEATHER_RATE.function()

        # LUNAR_ILLUMINATION = GettingLunarIllumination()
        # LUNAR_ILLUMINATION.function()

        # STRATEGIC_VALUE = GettingStrategicValue()
        # STRATEGIC_VALUE.function()
        return 
    
    def main_static(self):  # Статическая инициализация (инициализация, которая требует доступа к API с жесткими ограничениями или к локальным нейронам, поэтому воспроизводимость на сервере затруднена)
        TARGET_VARIABLE = GettingTargetVariable()
        table_of_target_value = TARGET_VARIABLE.output() # Эта хрень без заглушки будет работать часа 4
        table_of_target_value.to_csv("AirPrediction\\stabledata\\target_value.csv", index=False, encoding="utf-8-sig") # DataFrame перевожу в .csv табличку в новой папке stabledata


    
# Все это прогоняется на наших компах, поэтому все результаты находяться в папаке stabledata
# СТАТИЧЕСКАЯ ИНИЦИАЛИЗАЦИЯ
class GettingTargetVariable: 
    def __init__(self):
        self.client = OpenAI(
            base_url="http://localhost:11434/v1/",  #!!!!!! Если скачаете ollama у вас такая же ссылка должна быть
            api_key="ollama",  
            http_client=httpx.Client(trust_env=False), # Решение проблемы с тем, что ничего не работет, если прокси использовать
        )
        self.model = "qwen2.5:7b"  # Имя локальной модели
        self.promt = """
            Ты — парсер сообщений Telegram-канала о воздушной опасности.
            Извлекай из текста ТОЛЬКО начало воздушной атаки БПЛА и субъект (регион) РФ, где она происходит.

            ВАЖНО:
            - Реагируй только на события начала внимание/атаки/опасности/тревоги по БПЛА или ракетам.
            - Не реагируй на сообщения о "направлениях" атак в какой из субъектов
            - Даже сбитие БПЛА говорит об начале воздушной опасности.
            - Разделение между сообщениям производится ----------

            СУБЪЕКТЫ РФ (используй только эти названия, ровно как здесь):
            Республика Адыгея, Республика Башкортостан, Республика Бурятия, Республика Алтай, Республика Дагестан, Республика Ингушетия, Кабардино-Балкарская Республика, Республика Калмыкия, Карачаево-Черкесская Республика, Республика Карелия, Республика Коми, Республика Марий Эл, Республика Мордовия, Республика Саха (Якутия), Республика Северная Осетия – Алания, Республика Татарстан, Республика Тыва, Удмуртская Республика, Республика Хакасия, Чеченская Республика, Чувашская Республика, Алтайский край, Краснодарский край, Красноярский край, Приморский край, Ставропольский край, Хабаровский край, Амурская область, Архангельская область, Астраханская область, Белгородская область, Брянская область, Владимирская область, Волгоградская область, Вологодская область, Воронежская область, Ивановская область, Иркутская область, Калининградская область, Калужская область, Камчатский край, Кемеровская область, Кировская область, Костромская область, Курганская область, Курская область, Ленинградская область, Липецкая область, Магаданская область, Московская область, Мурманская область, Нижегородская область, Новгородская область, Новосибирская область, Омская область, Оренбургская область, Орловская область, Пензенская область, Пермский край, Псковская область, Ростовская область, Рязанская область, Самарская область, Саратовская область, Сахалинская область, Свердловская область, Смоленская область, Тамбовская область, Тверская область, Томская область, Тульская область, Тюменская область, Ульяновская область, Челябинская область, Забайкальский край, Ярославская область, Москва, Санкт-Петербург, Еврейская автономная область, Ненецкий автономный округ, Ханты-Мансийский автономный округ – Югра, Чукотский автономный округ, Ямало-Ненецкий автономный округ

            ПРАВИЛА ОПРЕДЕЛЕНИЯ РЕГИОНА:
            - В сообщении может быть указан район, город, посёлок. Определи по нему субъект РФ.
              Пример: "Шебекино" → "Белгородская область".
              Пример: "Тёткино" → "Курская область".
            - Если регион не определяется однозначно — не выводи эту строку.
            - Если в одном сообщении несколько субъектов — выведи отдельную строку на каждый.

            ПРАВИЛА ОПРЕДЕЛЕНИЯ ВРЕМЕНИ:
            - Используй дату сообщения (она указана в начале каждой строки в |...|).
            - Час бери также из даты
            - Час округляй до целого вниз (14:37 → 14).
            - Формат даты: YYYY-MM-DD. Формат часа: HH (00–23).

            ФОРМАТ ОТВЕТА — СТРОГО CSV, без заголовка, без пояснений, без markdown, без кавычек:
            <субъект РФ>;<YYYY-MM-DD>;<HH>

            Одна строка — одно событие.
            Разделитель — точка с запятой.
            Если ни одного события нет — ответь одним словом: NONE

            ПРИМЕРЫ:
            Вход: "|2025-10-01 14:00| - ❗В Белгородской области летает БПЛА"
            Выход: Белгородская область;2025-10-01;14

            Вход: 
            "|2025-10-01 21:12| -❗В Шебекинском районе очень громко. Работают ВС РФ."
            Выход: NONE

            Вход: 
            "|2025-10-02 03:15| - В Курской и Белгородской области объявлена опасность БПЛА"
            Выход:
            Курская область;2025-10-02;03
            Белгородская область;2025-10-02;03

            Вход: 
            |2025-01-13 00:14:29| - Волгоградская область . Тамбовская область . . Опасность БПЛА с 1:00.. . ❗️Радар по всей России - @radarrussiia. 
            ----------
            |2025-01-13 00:27:29| - Тамбовская область . Внимание по БПЛА от Воронежской области. . ❗️Радар Тамбов - @radar_tambov.
            ----------
            Выход:
            Волгоградская область;2025-01-13;00
            Тамбовская область;2025-01-13;00
            """
        # Сам промт, который возможно стоит поменять немного

    def get_singular_answer(self, chunk): # Получение ответа для единичного чанка данных, полученных из тг паблика
        chat_completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.promt}, # Передаем промт
                {"role": "user", "content": chunk}, # Передаем чанк
            ],
            temperature=0,  # Обязательно для стабильного парсинга
            max_tokens=1024, # Может стоит меньше токенов выбрать, чтобы меньше галюнов было
        )
        answer = chat_completion.choices[0].message.content
        return answer

    def get_data_from_tg(self, chunk_size = 10): # Вычленение данныз из скаченных логов паблика
        with open("AirPrediction\\stabledata\\logs_tg.json", encoding="utf-8-sig") as f: 
            data = json.load(f)

        all_messages = []
        for message in data['messages']: # У каждого собщения там много метаданных бессмыленных, этот цикл очищает от них
            if message['type'] == "message":
                if isinstance(message["text"], str):
                    all_messages.append(f"|{message["date"].replace("T", " ")}| - {message["text"]}")
                    message['text'] = message["text"].replace("\n", ". ")
                    # print(f"|{message["date"].replace("T", " ")}| - {message["text"]}")
                    # print("-------*")

                elif isinstance(message["text"], list):
                    add = ""
                    for object in message["text"]:
                        if type(object) is dict:
                            add += f"{object["text"]}. "      
                        elif type(object) is str:
                            add += object
                    add = add.replace("\n", ". ")
                    all_messages.append(f"|{message["date"].replace("T", " ")}| - {add}")
                    # print(f"|{message["date"].replace("T", " ")}| - {add}")
                    # print("-------!")
        chunks_with_messages = []
        current_chunk = []
        for message in all_messages: # Мы сообщения разбиваем на чанки. В нашем случае это 11 сообщений в одном чанке
            if len(current_chunk) <= chunk_size:
                current_chunk.append(message)
            elif len(current_chunk) > chunk_size:
                chunks_with_messages.append(current_chunk)
                current_chunk = [message]
        chunks_with_messages.append(current_chunk)

        chunks_output = []
        for messages in chunks_with_messages: # Сейчас каждый чанк это лист из сообщений, а надо за место листа один string
            cur_str = ""
            for cur_message in messages:
                cur_str += f"{cur_message}\n----------\n" # Сообщения разделяются именно тирешками этими 
            chunks_output.append(cur_str)
    
        return chunks_output # Лист из чанков и выводится 

    def output(self): # Тут просто собирается воедино взаимодействие с локальной нейросетью и разбиение на чанки тг паблика
        chunks = self.get_data_from_tg()
        dict_for_table_out = { # Это итоговый DataFrame, который мы хотим в итоге в .csv формат перевести
            "region":[],
            "date":[],
            "time":[]
        }
        for cur_chunck in chunks: # Просто каждый чанк закидваем локалку
            ans = self.get_singular_answer(cur_chunck)
            # print(cur_chunck)
            # print(ans)
            if ans == "NONE": # Если нет признаков, что очень вряд ли, то пропускаем чанк
                continue
            ans = ans.split("\n") 
            for cur_ans in ans:
                cur_ans = cur_ans.split(";")
                dict_for_table_out["region"].append(cur_ans[0])
                dict_for_table_out["date"].append(cur_ans[1])
                dict_for_table_out["time"].append(cur_ans[2]) # Закидываем в наш DataFrame
            break # Заглушка до того момента, как вы посмотрите и оцените
        table_out = pd.DataFrame(dict_for_table_out)
        # print(table_out)
        return table_out

class GettingWeatherRate: # Здесь тоже будет использовать API - у нее будут очев ограничения, поэтому нужны танцы с бубном
    def __init__(self):
        pass
    def function(self):
        return
    
###



# ОБЫЧНАЯ ИНИЦИАЛИЗАЦИЯ
class GettingLunarIllumination: # Егор далает
    def __init__(self):
        # Загрузка эфемерид (скачается автоматически при первом запуске)
        ts = load.timescale()
        eph = load('de421.bsp')
        sun, moon, earth = eph['sun'], eph['moon'], eph['earth']
    def function(self):
        
        return

class GettingStrategicValue: # Тайя далает
    def __init__(self):
        pass
    def function(self):
        return
###

if __name__ == "__main__":
    data_set = GettingRealDataSet()
    # main_data = data_set.main() 
    static_data = data_set.main_static()