import pyautogui, time, os
print("DISPLAY =", os.environ.get("DISPLAY"))
print("Taille écran :", pyautogui.size())
print("Position initiale :", pyautogui.position())
pyautogui.FAILSAFE = False
for i in range(5):
    pyautogui.moveTo(200 + i * 200, 300, duration=0.2)
    time.sleep(0.4)
    print("->", pyautogui.position())
print("Terminé")