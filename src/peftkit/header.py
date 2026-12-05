from pyfiglet import figlet_format


def welcome_note():
    text = figlet_format("\n PeftKIT \n", font="ansi_shadow")
    print(f"\033[31m{text}\033[0m")
    print(" - Train:    peftkit-train --help")
    print(" - Predict:  peftkit-predict --help")
    print(" - Features: peftkit-extract --help\n")
