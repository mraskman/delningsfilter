# Passivt Delningsfilter – Realtidssimulator

Ett fristående Linux-program i Python för att **lyssna på elektriska passiva delningsfilter i realtid** medan man drar i spolar, kondensatorer, motstånd, L-pad, notch-filter, polaritet och global impedans.

> **Obs – Version 1 är en elektrisk filtersimulator:**
> Programmet simulerar **inte** högtalarelementets egna akustiska frekvensgång, låda, rum eller spridning. Verkliga högtalares impedans varierar dessutom med frekvensen, men i version 1 används ett **fast resistivt värde** som du själv ställer in (t.ex. `8.0 Ω` eller uppmätt $R_e$ som `5.5 Ω`). Som standard är också komponenterna ideala (utan spoleserieresistans DCR eller kondensator-ESR), om du inte själv bockar i tillägget **Visa DCR / ESR**.

---

## Startinstruktioner (Linux Mint / Ubuntu)

1. Systemberoenden (behövs bara första gången):
   ```bash
   sudo apt update
   sudo apt install python3-pip python3-venv libportaudio2 ffmpeg
   sudo apt install libxcb-cursor0 

