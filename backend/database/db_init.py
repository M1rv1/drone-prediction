import duckdb as dbb
import pandas as pd
import datetime as  dt


def create_skelet_local():
    con = dbb.connect('/Users/misavasilev/Desktop/PROJECT/main_db.duckdb') ### У вас путь другой

    con.execute("""
        CREATE TABLE IF NOT EXISTS ml_features (
            region VARCHAR NOT NULL,
            datetime_hour TIMESTAMP NOT NULL,
    
            danger_from_neighbors FLOAT,
            attacks_per_month INTEGER,       
            attacks_per_week INTEGER,        
            
            cloud_cover FLOAT,               
            precipitation FLOAT,             
            wind_speed FLOAT,                
            visibility_rate FLOAT,          
            
            on_the_attack_vector FLOAT,   
            dist_to_threat FLOAT,
            strategic_value INTEGER,  
            lunar_illumination FLOAT,    
    
            attack_started BOOLEAN,       
            
            PRIMARY KEY (region, datetime_hour) 
        )
        """)
    
    REGIONS = [
    # Республики (Republics)
    "Adygea Republic", "Altai Republic", "Bashkortostan Republic", "Buryatia Republic", 
    "Chechen Republic", "Chuvash Republic", "Dagestan Republic", "Ingushetia Republic", 
    "Kabardino-Balkarian Republic", "Kalmykia Republic", "Karachay-Cherkess Republic", 
    "Karelia Republic", "Khakassia Republic", "Komi Republic", "Mari El Republic", 
    "Mordovia Republic", "North Ossetia-Alania Republic", "Sakha (Yakutia) Republic", 
    "Tatarstan Republic", "Tyva Republic", "Udmurt Republic",
    # Края (Krais)
    "Altai Krai", "Kamchatka Krai", "Khabarovsk Krai", "Krasnodar Krai", 
    "Krasnoyarsk Krai", "Perm Krai", "Primorsky Krai", "Stavropol Krai", "Zabaykalsky Krai",
    # Области (Oblasts)
    "Amur Oblast", "Arkhangelsk Oblast", "Astrakhan Oblast", "Belgorod Oblast", 
    "Bryansk Oblast", "Chelyabinsk Oblast", "Irkutsk Oblast", "Ivanovo Oblast", 
    "Kaliningrad Oblast", "Kaluga Oblast", "Kemerovo Oblast", "Kirov Oblast", 
    "Kostroma Oblast", "Kurgan Oblast", "Kursk Oblast", "Leningrad Oblast", 
    "Lipetsk Oblast", "Magadan Oblast", "Moscow Oblast", "Murmansk Oblast", 
    "Nizhny Novgorod Oblast", "Novgorod Oblast", "Novosibirsk Oblast", "Omsk Oblast", 
    "Orenburg Oblast", "Oryol Oblast", "Penza Oblast", "Pskov Oblast", 
    "Rostov Oblast", "Ryazan Oblast", "Sakhalin Oblast", "Samara Oblast", 
    "Saratov Oblast", "Smolensk Oblast", "Sverdlovsk Oblast", "Tambov Oblast", 
    "Tomsk Oblast", "Tula Oblast", "Tver Oblast", "Tyumen Oblast", 
    "Ulyanovsk Oblast", "Vladimir Oblast", "Volgograd Oblast", "Vologda Oblast", 
    "Voronezh Oblast", "Yaroslavl Oblast",
    # Города федерального значения (Federal cities)
    "Moscow", "Saint Petersburg",
    # Автономная область и округа (Autonomous oblast and okrugs)
    "Jewish Autonomous Oblast", "Chukotka Autonomous Okrug", 
    "Khanty-Mansi Autonomous Okrug", "Nenets Autonomous Okrug", 
    "Yamalo-Nenets Autonomous Okrug"
    ]
    START_DATE = "2024-01-01 00:00:00"
    END_DATE = "2026-09-20 00:00:00"

    HOURS = pd.date_range(start=START_DATE, end=END_DATE, freq="h")

    SKELETON_DF = pd.DataFrame(index=pd.MultiIndex.from_product([REGIONS, HOURS], names=['region', 'datetime_hour'])).reset_index()

    
    con.execute("""
    INSERT INTO ml_features (region, datetime_hour)
    SELECT region, datetime_hour
    FROM SKELETON_DF
    ON CONFLICT (region, datetime_hour) DO NOTHING
    """)

    print(con.sql("SELECT * FROM ml_features LIMIT 100").df())

    con.close()

def create_skelet_server():
    return


if __name__ == "__main__":
    create_skelet_local()