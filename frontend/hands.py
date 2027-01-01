"""Original hand illustrations for the game board."""
import base64

PATHS = {
    "rock": (
        "M28 86V76Q15 67 15 50V34C15 24 26 21 31 28V23C31 13 44 12 47 20"
        "C50 10 63 14 63 23V26C69 19 79 24 79 33V49L83 52Q85 68 69 78V86Z",
        "M31 28V40M47 20V40M63 26V40M81 53L70 42Q67 39 61 39H40"
        "C34 39 33 51 44 54H55Q44 58 45 68M30 76L38 77",
    ),
    "scissors": (
        "M29 87V78Q16 70 16 55V46C16 38 24 36 29 40C29 34 35 32 40 35"
        "L31 14C27 3 41 0 45 10L56 37L68 10C72 0 85 6 81 16L68 48"
        "Q85 48 82 62Q81 72 69 79V87Z",
        "M29 40L34 52Q38 63 29 65Q23 66 20 61M40 35L46 47Q51 56 41 59L35 58"
        "M70 48H57C44 48 45 62 57 62H62Q53 65 52 72",
    ),
    "paper": (
        "M31 88V80Q22 73 17 61L8 46C3 35 16 31 22 41L29 50L23 21"
        "C21 11 33 9 36 19L41 39L39 12C38 1 52 1 53 12L55 38L59 14"
        "C61 4 74 6 72 17L69 42L76 27C80 18 92 23 88 33L81 61"
        "Q79 73 69 80V88Z",
        "M29 50Q44 53 44 66M55 51Q65 48 73 51",
    ),
}


def hand(label, color):
    if label is None:
        return '<span class="unknown">?</span>'
    fill, detail = PATHS[label]
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" stroke="#20233f" '
        'stroke-width="4.2" stroke-linejoin="round" stroke-linecap="round">'
        f'<path fill="{color}" d="{fill}"/><path fill="none" d="{detail}"/>'
        '<rect x="25" y="79" width="49" height="14" rx="5" fill="white"/>'
        '<path d="M34 85h5"/></svg>'
    )
    encoded = base64.b64encode(svg.encode()).decode()
    return f'<img class="gesture" alt="" src="data:image/svg+xml;base64,{encoded}">'


def poster():
    return (
        '<div class="poster" aria-hidden="true"><i>✦</i>'
        + hand("rock", "#ff997d") + hand("scissors", "#ffdc55")
        + hand("paper", "#70ddc7") + '<i>✦</i></div>'
    )
