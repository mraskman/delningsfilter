"""
example_filter_core.py
======================
Demonstrerar hur filter_core.py används direkt från Python utan GUI eller ljudkort.
"""

import numpy as np
from filter_core import Crossover


def main() -> None:
    print("=== 1. Skapar 3-vägs delningsfilter vid 8.0 ohm ===")
    flt = Crossover(impedance_ohm=8.0)

    # Enkelt 1:a ordningens högpass på diskant för tydlig jämförelse
    flt.set_diskant([{"typ": "serie_C", "varde_uF": 2.2}])
    info_before = flt.analyze_way("diskant")
    print(f"Diskant (2.2 µF @ 8.0 ohm): fc = {info_before.fc_hz:.1f} Hz ({info_before.filter_type})")

    # Byt kondensator från 2.2 µF till 10 µF
    flt.set_diskant([{"typ": "serie_C", "varde_uF": 10.0}])
    info_after = flt.analyze_way("diskant")
    print(f"Diskant (10.0 µF @ 8.0 ohm): fc = {info_after.fc_hz:.1f} Hz")

    print("\n=== 2. Byter global impedans till 5.5 ohm (skrivet som '5,5') ===")
    flt.set_impedance("5,5")
    info_55 = flt.analyze_way("diskant")
    print(f"Diskant (10.0 µF @ {flt.impedance_ohm} ohm): fc = {info_55.fc_hz:.1f} Hz")

    print("\n=== 3. Testar DCR på basens spole (4.7 mH) ===")
    flt.set_bas([{"typ": "serie_L", "varde_mH": 4.7, "dcr_ohm": 0.5}])
    flt.set_use_parasites(False)
    gain_ideal = flt.frequency_response([30.0], way="bas")[0]
    flt.set_use_parasites(True)
    gain_dcr = flt.frequency_response([30.0], way="bas")[0]
    print(f"Bas vid 30 Hz | Ideal (DCR 0.0): {gain_ideal:.2f} dB | Med DCR 0.5 ohm: {gain_dcr:.2f} dB")

    print("\n=== 4. Frekvensgång (SOS) vid utvalda frekvenser ===")
    freqs = np.array([50.0, 250.0, 1000.0, 4000.0, 12000.0])
    resp = flt.frequency_response(freqs, sample_rate=48000)
    sos_dict = flt.get_sos(sample_rate=48000)
    print(f"SOS-sektioner: bas={sos_dict['bas'].shape}, mellan={sos_dict['mellan'].shape}, diskant={sos_dict['diskant'].shape}")
    for i, f in enumerate(freqs):
        print(
            f"  {f:7.0f} Hz -> Bas: {resp['bas'][i]:6.2f} dB | "
            f"Mellan: {resp['mellan'][i]:6.2f} dB | "
            f"Diskant: {resp['diskant'][i]:6.2f} dB | "
            f"Summa: {resp['summa'][i]:6.2f} dB"
        )


if __name__ == "__main__":
    main()