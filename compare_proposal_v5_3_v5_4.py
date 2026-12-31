
import base64
import zlib
import io
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = BASE_DIR / "Dialogue_Summarization" / "analysis"
V54_FILE = ANALYSIS_DIR / "message_information_features_v5_4.csv"

V53_DETECTED_POPULATION = 28982
V53_NOT_DETECTED_POPULATION = 243010

EMBEDDED_SAMPLE_B64 = """
eNrNXVuP3MaV/iu0XrwLtK3mncw8CEFiZPchieFknxYLoUgWuxmxyV6SPePJYgFpgHhkCIYDZCUBYy18QUsryCNZECBhBATyX5mfslWnLiS7m92l7hlOXqSevg3nq6pz+c53Dv/9v67tozSJUJXk2c0kuvaLa58Oh/q1wbUwz/ZxUTZeaD0zjHTDGw4d8s4JLks0wjeneZnQ1679QrcH18opRrdwQT73byX5T76NPHE+v3/++Kvz+U/n83fa+fzt+fzF+ePj8/mRBq/cOZ9/Qx49IK+ez8/Io/n547vs3efzl+ePb8PbyKP5U/bD2/PH987nD8kPN8jvmRY5uRKU3kyyKAlRlZNrGJLrQZNpim+Oinw2Jdfwu7y6+Wtc4bDCEb04lM3IR+RnUxTgFD5X4P0EH9zM8gqX5HO/LG+VWpwXWpKRfycAhoaCfFZp0wJPUQHP7Gn/OcMlfTTQyCc1pJWz0Yg8gyMNhfT5j6/992Al9sZm7PUw0GPLMFZi726AnoB5T1taAQr6FwPy8Nn5/Ofz+aPz+d/hDfAA3vOX8/kJPPWN/MxdjS7B/N1AS5MKFyhNDy9/AT75nOBclrjUUKbl0ySDBcgIrmJl0KjAeIKziq9LnOdRJ9zmZrgj5IehHVor4XaacP+yLJOyQlm1gDnB7ux8/kprbvQnZLuyf9lq0P/ewBavn6ML9Qo+Qfe7VuGspH8tA//Skf4MT/OiIjhrBI4QF2RXZznfvlpSauwbcDe21mZsQzcy9cDXV5uRTXv5BOChKP0I2/blYNFacOugwU4mT/xtsGhwnsIn79Nvgs3M0f2gA159Cd7N0OpL0P46KchnSq0aYy0n/xTalEBCYK1ybYQrrcAoOoRdnWK0j/c46h/lRUL2NTEiEXxBso87wbc3g2/jGMV2HK4G31cGn2zvU9i91IoQA30kDDRgPJDb/iWD9wkg/oq/SYPn37aMyiM4G3Mw8Mfsfe8ud0H+wMxzqQV4lGRZko1gbUZogq9T7PeT6pAsDlkbslidmDubMcfUdEfG8IIwvw+7+gUz3C+JqQtnpXSPc4beWzgQsA5v5Nu5dXnB1mLxvf1gDVdLoSYb/yAvbhHzcgCbfoJxRZ9PUbUGbXcz2n7sOqFnodVoeyq2+y1Adqe5iwGpZzI8+ZqgqSURRhw/+tZ6ociHjs7nr5lNfwLf8EBubGaUesT+X7OqyKNZSN2nNsnJax+Ncgo1j0/WRSbeZryNQLcdFG9pzhtQ8+39GCK772UQ8h3BB35+B55x/nDJevTpFccoG2ESCBLHPCH2G1WzAoOPFN/SCaW/GcrY0yPTN92VUJrKduI+IEiN6kPYey8gsqaPXvW88YgJxas93jRFxNmBse1CTB8qhMWuNww63ZlCoJbfQoftw/sIHn0lY7IzBtgD8E9kJ57IAO3SoFyRgoQhnvLgYUbW/kMaiuEQR+1zTJGtyN9LkJ2O8yrfI1FFOc2zEoucJMMHG7eqrpAL6rGtI9+2tzv1i4nFdwDu/YYx5SlLvSz/EG7sUxb+ltJbUUNAlgTv46zxI0Gqwp9XWh5rqCiIxaCv0XywmBZJ2b3hFfJAHLmOHbj6djn4UvBc72/pptpwkkf/w94nPhHhkDi+joCjnyDiAFXhGDAdoYRlgnBV8FRM4ocDVHSmKLpC+heYlm9GprkSZVvdpb1mYPPN/ETs2BNAnWz/Z+Dv5u8uP4MmOMwQTR6kReCZMg8JtDLEWffOVEjr0FD37GEQbIXZKufF992cEUAs7m0mb+9WnP7BIs1xH9ajftO9Gz3FufSr6XbMmOebkCwij2CrJtwtSs6iE3WFfC4IkO7GeocDHCoyFTS+5dEuSef+l6F1yg68yKs58fac/fcM6A3iDp80jPYbsCE/sXVj2SAj6Y4vmiPSV5N0qyKNcowKrAVJcYiyZI8ySLAAAN/1AgNpxzgk7U8kLK42kHW6QsJnYceIrdDfNeGTDEdAr5F4k3QW3mL25A4s1lfC2vAE5RV84OtLDUV+k+fRQZKmGmasHFCfLZIowHTnb6KKdJVczrVD07K2D++I+8V8Y3Nvxvfv99x5iSSC7OQ7Mt37FpB9yRbhjJ+NY8FOiFPAkpQ+yU+2lyPBzXELTjc9MS9F3om0QhZn2kFooy5Sbv2WDcYoGWiIbAl6KbBXF0zJ82Yq/LQPh/cZO9glcXdhQt4eolQbkZ2rHSTlGJd7LBzOxK7dGBIrZG/20HBjM1hNPBgKpvhgjCoSSRaD+ogLD9YMI076jnp/H8fkjwSeMteSeNnKgicjmBI4Ivh7Cdi1ke3C1FDI7wzLHsZ+3JFm6MqWdJFUOAWr+ZZ5qpMrY8MYD0MOcUlD6k1co6GQlzl2bFlRjFcDtgEvTqAPyAoTM35rVlSI2vMyJyubpx9cUZ0HjFyYkh1HwOrERiF3CmPLjAND384tt8LK/4P9xJ3BF+fzL4nTqOsOD9n7PuinMolk4bHhEMIiCW/hSpvQVKkTNIVUyHCsyDAic5tEX5ArS8l8XfE9AyBPrub40R11C05gTJ1rns44ibLhHFoqVB6OXd1DO8Tlq+LAPKfXW66ohvdJI/PL0BCLuDPKdYhwTysrPKVESM180PdURTLtxFMhz8G+hbwosLeiRqVdq08x3XVHLGJmXmGJ9ngta7E0h+lJZXAwPgS4piTOyyjjTFKXOBmNKdmkRDMbCukJ8jw/HDrxSiwtla35NwDyuHG2l9Qd63QFb5m1PBFE6tENDUzoU1kV/x7ia8bDnrWVCA35x7y/3b/gskks9Gny5z8j7V8ohQL+CqUVicklx1KhGdn/nbm9oZD9BJFvYcNxdg1+GoXyF5CzP6S7m9dTLpXIXoPjNEWhMA55EZFgEpg7LUrKcFaW4qUIr9nrnkq9e4hcY2hsnUFWY5SRg3mIkIjLj1j8yAQ08w6ZzKWbiz+y61qMxdWMhEI2gw3bdkzk76bSYCsrq/5Prny70cCSXlMXNKZCUhJYyMXD0NnBtzc44meChqeH86faop4yy9fUqnC64hH7r10EHWgifbz0rferfDIB70TOBok2kwkGaRCCU9vkgjbtQ1MhoUGObxB3Ze5IK7dsoHDxPwDvc0QfLFNBIkYVUpBLJdX+QFJlYHjYKSb5c0hATiqQtBFnk5KIi5GUmbwgxmFAng0xbEG5DlgazjyLZaBFwQUz0bkiKlJErPtuYFrbhg/LJdd6Re6voOUah6TFirxaJJl7qcDy8kkSJCnTB2kRg7dC5a29xrJdXyy9bjwNCtmYbdiuE7vG9rpEaXmkfrMlc6Hx1DeAMiNBv4VzwwLoOzWT92WTDH2rEoZdvBpjIqqA+yjkmtx9lJCPwcp0oqyQvAWhE8ShGV2GzeEbl0W7Z7LS8o6FEl37f7mmBS/d6NkoJVlFdja3KYCCMC5oRisnLUlutJ+EnRVFUyHnC61Adz23g8syVHa7VA08fs5wfsQQ7xAPDGq/+xcwOlyz9QUr1S7Lc+ElpocWy8gzmHrFeWWdffBIBODvenDTWZwUE56ccHkpJOW4ltuB96brdgC+PNeCYg3LZjoqEXfoDiNzl1Wrj1Arcxdqao7rCbx2ImKiplhHLi9fpGfyTK06YFfq2elCMFlPFqZsKWjtmJLCzX6DzhVRyCMNN8SWY29Zjmxrc9prsqiVkri/lg0Ez6SbeAgO5it4/UdRYTtm6j6+dP2VhaAMzAitZow0Soo0poLraE+ryJGB5g26erxQvOjLyarRBAf48tEsiXCadKsoTIV8NQwMHNmQ2W6h73nMDofwF2dglBq1zPrw1JEUD62ei0jqrPOgHPVYAOBpNz0OVTErO3kU01dpOHBM2+gqx28jTakd9lMW/tTSky9hczOJBFO0L/CKbSHblQkwx2ifCtXiGOMFFVsX1JZCamzZjmkaVrBVmxJHmoSmuPqQMm3iVALBXBJgcD9kAVVEMZKv/ds7kVHIY2M9jhwL6ztpe5lUa1lTzpnUG1e2m8hagShPyMk6kVLIL2OEjQB35JfvcVxfgD28w3pQepJ9/RZV41mBmM+IaFUuW+u+LZVetNC30TDAu5yptQLPxb7Ae027f1fJrvWDLrFZ9Fxyq3UwTkjAdIAY/UETEniShLFjNJ3irOwE3VIhOXzdQC7a6rg2AAVZZTN2YlUTnmSc8BY0AeXtlkfhi1ZTfR/0Qe1NU5RkpSglFyiOk7DBKm/sZrUUMjsriIZuFEUXJpBrpAcrE7ueOslkViXcRoQ6iQhLIZcyUOSFur9bb007ZF+pHbzdimnOWpROm6rjiF8u1QZyIu0gqcasGCo7HaZMoEmCwhIdltqHK67sQ9o4Sak6lIX4Otm/GcNLy7O0ey0UsigTm7aDI2f7qik0jYV5muIRFg3AdcLRgPuUb2K6RoyGfqUJyfhrsA3f9lVm+rQg7pw4shW976hx8Z3AKqQ8gW1Hge0FF1Tm/P0MjqAkYp6JnPOdKKYcsSayul21txIU6zKlNSi4yE7UFJIaMzZwbDjB7sLvtn1o1e6/AXBr6/CS5ZBfsg1JEvqvmbbuuJbrtyqjL2Sx6r7kkftqefgMhyhNgXmhr+QzyhinqbafEJS6kLcVchxfH+qW6Tu7SlFWyaEWS8n/QPIoUM9Cy+smfZStkA55sR3ptm/u0KW7Mgxo4FtXVE8F88R28RNNtv33ZAM+ycKcpAUjnj3BVwGTVNG8qaww8LBbtPzbhsosCxyEvmlciBStge+ippYbAMbozUWjs2gFWapiNDnZpfxjDUF+QTFGROxARzJLU4o9Xr/QCgSvUj6qyfuxhhGpx58VJYZjsjY0tpUmj4QosDvEWerJbzviqwcx/MiEqwz1u5Lto3blcotJv2r8kQS/nCRoBNYAEyAxLRqBY5Ty1ek4z9T6qm2Veh5JNbzYuciJI0tM6nJA/ZJpzFsVoJZm4/JrDzRIpnDyv4/KNHi+vKeRc17Nyut1NWIgeiJq6T49DaxneMPGVpk84nq6YxnxBeV8WtOa16NdlkupvfVo134TpbfkKIuBFkAlRzYFx7MMsCwZSdTE6KMwzUH5xst0dFWYyoNYmEzWIjYeCRUNqI49f+iZ2x2Jzga0pnkh2zxKSmj0fw9rc9Hi+LZJEVfUCZ1CImihwHORY2/d57NAUq7iK5bGGy3BDUA2fe3fm9OP7vbbBs/aWuG3YCELa5gdaBekhqcTdpXKmKE7YaeS03gv7QufqlU2cm5Z1P9ZuseW4oJr9O6vkQz8VdafG/RJr/2BK4Z2bTQWCrmmHyHLtJxdNXgP6y7jdjNmo5wBcJ+I7qwe6/Q1jBEuSdjNAkFa0oD+Sii8MIVyQglm2uWKs3rEX4t1ojKZolEtVhm64ah0w3muY/m4w4Wam4ducCv9muHLJhQ0aELeYf9AcCXvajXqG/Hck5aZqSPN/lSn7E/ex+khHSJFV2fdtD9HZZjJ0MfID1bHh8Z79dBLVZ3Uad2WM+fqHx7JFEgKeRXClIuX0AlLfaiFKKN7dUTsRnZ4QDIe2sgbohlLa3gZoBNjQ0WEMkQosuOtqljMLNfD4Z40zbQiyddXwFHzfKItb0+LcmJXQK1blTiNRSkFLLZa6ugopI6u7hpDPfZ3CEwWVSDzZu3wiJnwJdVDa7biA4hVntROkI2JeC7mdTyVWx+YA/qxXtRwXIdV7/jJrKSGPItSzIKVpJrxpGeMJ2SZ9mlLM6IuoWykR5sNuUJCShImV8eWt10u1DDfP7EEU7YMUDhZneBbpk08Bpx/btIrd9fPu1o1S7NX/vGTLMoL3gQMfCONLqci5BzhCkJOpmckTjokydIhdcok0O9cE1uFeNFNzzIvwgkERd6Oc84ATRLR/71jAuaa8ObyrH6TFghTjNaJfxxHabCrb9qxu22FrKFIJ/Ern654OkbJ5RsHTpQU0MnCf7kS/eQoJIyhZ8WB72+fMNKOCY1N2Vg9rWDdTJjOLsz7Mvi+I+YpPa25lN7G2bWn19Wiryn0V5bjfLrdFDtHIaf0bd31jAhtY4dH4M4HQqlICWEQwgNtPIDluqomQAX9vaOQ9kUeCj3suRdSYmzFvw12+kWz4Zpl3MyBzXmhUKsF9nxC6Cpr+qRXaf1vyZ+9RtMNxnRPMV5wVUqOXmwGRmBtlYC3mIxT8OavZNZxmxVybvcXIINCq8wnmNJxJUo6MzdXRVXpoMgJOobOKfVDUe7mRh1C1exy17T8U0lL8FC2Fw/VOd4Mfw6CrabwjbIRTbkG16534qzS8+cFvuXH0cWNnQS91lo969VIuGR/f0vPqqToclVyNEd3/Mjwt48yu/alUKfT9HPR3j5eLLT2dtYxr57S0OoAifS4vldGJ5YqNxLAgWmFsbPrpgS3MkWHYL7X9qoPWhUmpqUliL74oB+6nVwjTJmdTHCUkHQ2hQQoTrKkHPMpKygr1xMJrq3Sc+36ut0xdk+RZlwamSfbf17Ie10ct4p4c7kai9MU6BanW/pGfyQjZxYPMFqndHFVNJyxNYytrihKSTgoE37yV9LAOAvHDabxgx4SRxp+R+WqTvIPG424lIddP17BVUiXIuyg0LatHQo9reGDr2DvzRdvYdMgsPion+eSAGFzH+nerIkt3rcjb2TRd3FncSKatK1kTbCYvZiXnap3V2UKpIMdz4njXYUSrX6BN/DDs7rVbE3z7eum1zqF579bsMgPrkYMJ0udFbC20IFAk1OmRk4qofsuNs/xc1XGr8SRbw+75qu/X6d/VRxKEdYEHQZ4reSwde+cry99bu9nYmZFSa+T3RmENlFqFDOqU2F57HU520JwtGQhou5b6tAJ4PUIjK6V8FRa2izkWqa/uv1mw2BUVA6gc+ywpsNh+4LElqZdfQ3+ZtNj6ZUosVqersL2+XrkGbv0ea+dorShZ4HLY4XEc2EquLyJUHMsMqdqrpSVmaBbou2+E3yVfMyMI9f3vO0qwc9kHtC6BQDnBiR6ZxLEVfLM5fn2Z7BMT1d3Mkk51u0rmoop/CUgQ9eA/BORCPogn6WRNsZp53xCTyGvC33X9IbBcGuuTEzFOW3SvADraykiPIId/3LRrfbN2HbdeQSGFFH/yGfeb8/degrZnxUHJpUU7to20rAzP8JDNqL6VR0sfiEyFzYMp66vMVtEVuGswU5+K77kRffZuXSpLRv8AfQ6TuELtH2czXA9oqUWxjHpOb2BBtVEXW9oDxfEz0orZ6vMRjXsIAr8CxDQiaJIt4yOrxYckTeswvHsshvY6skroLKlx0OGjw10xVAWOiwySOlc8ki04tNxqXIU4pr4RSH/dA1fd0PkbOcqpD7oqLbzPzBBuWTiabr/T/kURK3/LPf50dqhXJdW2Kc8E5UbkiiXfMWhxq9rWRLXfWcCTyVJjUNdD0xn51pnKxZvecy2qxU7Pk2CAkFAedVjyzkZIC5oU9bjqWg8dRvptm9dYF/wilFAP6we+Mv7V75mw26a7vZYzH6a5FWyT7bbld79qKxm0SFbAIY4u38iuzT6PEbhmEWenWuhkIEGyHJ9v+OOw+81NIVvbjGxeqX+Z7C4+6mt+fjjj3vSfFaiKAVD5pk2iFiQiNaoqH5/lOyDgoubEGKusXSFe9o+Gs2wEN92Ye4r5Jpu7A1RYA938Iwrm77b45P/lAfNg/FU3hKh2bhJH73hHchNyovFQ49YAae3QuuIdgvRtqGA7LX9Zhcy/WNU5v75CimtbZKcCiFjB6p2ubIt06nasNyrb80o5zSJTs8r0YHywRrVOJ+NxnCnIXoW4O6M5d6q1u9Mw58nJbsFXoTR0lgs6RvKiq5c56IopLpDjyQbXTcg2H4SR30HkO6O+1PRE9CvwFmt9uArZKUodlAcOGgL0W1rPGg3jKu7324wc/+8dcuw1XTAcf8zTZYrGAGmJyCfdYOtMjLG9ix/2DHhSc16LI+Fbt1/mL38uNXwtphh3u2xGlSH3ElJ61GVkNJyXWFI7ESUKzGOvsrUGA/rYdcNljZm/PXEu+bwHTEWrwaZ5TSPB4uTO48bTeNqkF/o2K3ra8huKj8iqX2aE3Msp6ZwMDoBV0gd/aHpYdcytwvH580iXGucavNu8GJsJ2MOea1YNgBR2pYNmhREY/2V9ZiaV1KY/loEnT3Y699ATCgiEykFY/UK3raZ0qHocbLYuSnHRmJ27yza6U+96dpiha8ypMZEJvHH0ZZdFu17o7ysb/FRo77Yw/9SMCvvWnej6VNMltDSUT4LUnk/CYVJ577Src1DzwmH8Y6T11TvtdvzzXMbfW30NrqdQKlUK4NQx8NdVE3cJt+Xo0pPJbMn8vMV93D7WQ7+7WWkzB8xHSiz8iajFaW6w/aMA1qwZJ2xUIksRrPlPhL16RH6UCGBdHzDt7w42On880ER9ET/xBr+6njvr40ZyxCCNGavLe1zXs1vxoz3elLo1ql9TMfHFmjh/mjEl86KAmoYou9nMU75j/8HTFeZyg==
"""

def normalize_text(value):
    return " ".join(str(value).strip().lower().split())

def calculate_metrics(actual, predicted):
    actual = pd.Series(actual).astype(int)
    predicted = pd.Series(predicted).astype(int)

    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    accuracy = (tp + tn) / len(actual) if len(actual) else 0

    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Precision": precision, "Recall": recall,
        "F1": f1, "Accuracy": accuracy
    }

def print_metrics(title, result):
    print(f"\n{title}")
    print("-" * 50)
    for key in ["TP", "TN", "FP", "FN"]:
        print(f"{key:<12}: {result[key]}")
    for key in ["Precision", "Recall", "F1", "Accuracy"]:
        print(f"{key:<12}: {result[key]:.4f}")

def weighted_metrics(df, prediction_column):
    weights = df["sample_group"].map({
        "Detected": V53_DETECTED_POPULATION / 50,
        "Not_Detected": V53_NOT_DETECTED_POPULATION / 50
    })

    actual = df["manual_proposal_label"].astype(int)
    predicted = df[prediction_column].astype(int)

    tp = weights[(actual == 1) & (predicted == 1)].sum()
    tn = weights[(actual == 0) & (predicted == 0)].sum()
    fp = weights[(actual == 0) & (predicted == 1)].sum()
    fn = weights[(actual == 1) & (predicted == 0)].sum()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Precision": precision, "Recall": recall, "F1": f1
    }

def main():
    print("=" * 68)
    print("PROPOSAL DETECTOR VALIDATION: V5.3 vs V5.4")
    print("=" * 68)

    if not V54_FILE.exists():
        raise FileNotFoundError(f"V5.4 output not found: {V54_FILE}")

    sample_bytes = zlib.decompress(
        base64.b64decode(EMBEDDED_SAMPLE_B64)
    )
    sample = pd.read_json(io.BytesIO(sample_bytes), orient="records")
    v54 = pd.read_csv(V54_FILE)

    print(f"Embedded validation examples: {len(sample)}")
    print(f"V5.4 output rows: {len(v54)}")

    required = [
        "validation_id", "conversation_id", "message_position",
        "speaker", "message", "proposal_indicator",
        "sample_group", "manual_proposal_label", "review_notes"
    ]
    if not all(col in sample.columns for col in required):
        raise ValueError("Embedded validation dataset is incomplete.")

    for col in ["conversation_id", "speaker"]:
        sample[col] = sample[col].astype(str).str.strip()

    sample["message_position"] = pd.to_numeric(
        sample["message_position"], errors="coerce"
    )

    conv_col = "conversation_id"
    speaker_col = "speaker"
    position_col = next(
        (c for c in ["message_position", "position", "message_index"]
         if c in v54.columns), None
    )
    message_col = next(
        (c for c in ["message", "text", "message_text"]
         if c in v54.columns), None
    )
    prediction_col = next(
        (c for c in ["proposal_indicator", "proposal_v5_4", "proposal"]
         if c in v54.columns), None
    )

    if conv_col not in v54.columns or speaker_col not in v54.columns:
        raise ValueError("V5.4 output is missing conversation_id or speaker.")
    if prediction_col is None:
        raise ValueError("Cannot identify V5.4 proposal prediction column.")

    v54["_conv"] = v54[conv_col].astype(str).str.strip()
    v54["_speaker"] = v54[speaker_col].astype(str).str.strip()
    v54["_prediction"] = pd.to_numeric(v54[prediction_col], errors="coerce")

    if position_col:
        v54["_position"] = pd.to_numeric(v54[position_col], errors="coerce")
        left_keys = ["conversation_id", "speaker", "message_position"]
        right_keys = ["_conv", "_speaker", "_position"]
        method = "conversation ID + speaker + message position"
    elif message_col:
        sample["_message"] = sample["message"].map(normalize_text)
        v54["_message"] = v54[message_col].map(normalize_text)
        left_keys = ["conversation_id", "speaker", "_message"]
        right_keys = ["_conv", "_speaker", "_message"]
        method = "conversation ID + speaker + message text"
    else:
        raise ValueError("V5.4 output has no usable position or message column.")

    right = v54[right_keys + ["_prediction"]].copy()

    if right.duplicated(right_keys).any():
        raise ValueError("Duplicate V5.4 rows found for matching keys.")

    merged = sample.merge(
        right,
        left_on=left_keys,
        right_on=right_keys,
        how="left",
        indicator=True
    )

    matched = merged[merged["_merge"] == "both"].copy()

    print(f"\nMatching method: {method}")
    print(f"Matched examples: {len(matched)} / {len(sample)}")

    if len(matched) != len(sample):
        print("\nUnmatched examples:")
        print(merged.loc[
            merged["_merge"] != "both",
            ["validation_id", "conversation_id", "speaker",
             "message_position", "message"]
        ].to_string(index=False))
        raise RuntimeError("Not all examples matched. Stopping safely.")

    if matched["_prediction"].isna().any():
        raise RuntimeError("Some V5.4 predictions are missing.")

    matched["v5_3_prediction"] = matched["proposal_indicator"].astype(int)
    matched["v5_4_prediction"] = matched["_prediction"].astype(int)
    matched["manual_proposal_label"] = matched["manual_proposal_label"].astype(int)

    m53 = calculate_metrics(
        matched["manual_proposal_label"], matched["v5_3_prediction"]
    )
    m54 = calculate_metrics(
        matched["manual_proposal_label"], matched["v5_4_prediction"]
    )

    print("\n" + "=" * 68)
    print("UNWEIGHTED SAMPLE METRICS")
    print("=" * 68)
    print_metrics("V5.3", m53)
    print_metrics("V5.4", m54)

    w53 = weighted_metrics(matched, "v5_3_prediction")
    w54 = weighted_metrics(matched, "v5_4_prediction")

    print("\n" + "=" * 68)
    print("STRATIFIED WEIGHTED ESTIMATES")
    print("=" * 68)
    print("These are extrapolated estimates, not observed corpus counts.")

    for title, result in [("V5.3", w53), ("V5.4", w54)]:
        print(f"\n{title}")
        for key in ["TP", "TN", "FP", "FN"]:
            print(f"Estimated {key}: {result[key]:,.1f}")
        for key in ["Precision", "Recall", "F1"]:
            print(f"{key:<12}: {result[key]:.4f}")

    matched["changed"] = (
        matched["v5_3_prediction"] != matched["v5_4_prediction"]
    )
    changed = matched[matched["changed"]]

    print("\n" + "=" * 68)
    print("PREDICTIONS CHANGED: V5.3 -> V5.4")
    print("=" * 68)
    print(f"Changed predictions: {len(changed)}")

    if len(changed):
        print(changed[
            ["validation_id", "manual_proposal_label", "sample_group",
             "v5_3_prediction", "v5_4_prediction", "message"]
        ].to_string(index=False))
    else:
        print("No predictions changed.")

    for title, condition in [
        (
            "V5.4 FALSE POSITIVES",
            (matched["manual_proposal_label"] == 0) &
            (matched["v5_4_prediction"] == 1)
        ),
        (
            "V5.4 FALSE NEGATIVES",
            (matched["manual_proposal_label"] == 1) &
            (matched["v5_4_prediction"] == 0)
        )
    ]:
        subset = matched[condition]
        print("\n" + "=" * 68)
        print(title)
        print("=" * 68)
        print(f"Count: {len(subset)}")
        if len(subset):
            print(subset[
                ["validation_id", "message", "review_notes"]
            ].to_string(index=False))
        else:
            print("None.")

    print("\n" + "=" * 68)
    print("FINAL COMPARISON")
    print("=" * 68)
    print(f"{'Metric':<15}{'V5.3':>12}{'V5.4':>12}")

    for key in ["Precision", "Recall", "F1", "Accuracy"]:
        print(f"{key:<15}{m53[key]:>12.4f}{m54[key]:>12.4f}")

    print("\nValidation completed.")
    print("Caution: labels are assistant-reviewed provisional labels,")
    print("not independent human ground truth.")
    print("Weighted values are estimates, not confirmed corpus-wide counts.")

if __name__ == "__main__":
    main()
