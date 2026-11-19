import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

if __name__ == "__main__":
    print()
    print("Это тестовая прога, которая должна быть сложнее (это делает Андрей)")
    print("Щас будет проводится первая инициализация тренеровочного дата сета в бд и обучение")

    for step in (0, 1):
        print()
    
        print("Что хотите? (1 - инициализация БД; 2 - обучения на основе данных из БД)")
        ans = int(input())
        print("")
    
        if ans == 1:
            script = BASE_DIR / "backend" / "pipeline" / "!_get_input_ds.py"
            subprocess.run([sys.executable, str(script)], cwd=BASE_DIR, check=True)
        elif ans == 2:
            script = BASE_DIR / "backend" / "model" / "!_initial_training.py"
            subprocess.run([sys.executable, str(script)], cwd=BASE_DIR, check=True)
        else:
            print("Что-то не то написали...")
