# Audi A4 B6 (8E): which value is available where?

Measured on an Audi A4 B6, 2001, 1.8T (AVJ, Bosch ME7.5). Other models, engines and model years may differ.

> **Note:** This overview only documents which value is available where, and how much work and intervention in the car it takes. It does not describe finished features: `read_from_canbus.py` only reads the infotainment CAN, not K-Line or the drivetrain CAN yet.

## Useful combinations

| Combination | What it offers | FIS display (top 2 lines + center) | What is missing | Hardware on the Raspberry Pi | Work / intervention in the car |
|---|---|---|---|---|---|
| **Infotainment CAN only** | • control the Raspberry Pi with the RNS-E buttons<br>• speed<br>• RPM<br>• coolant temperature<br>• outside temperature | ✅ | oil temperature, boost pressure, battery voltage, fuel level | 1x CAN | **Low:** tap the CAN wires at the RNS-E |
| ⭐ **Infotainment CAN + K-Line** | Infotainment CAN values, plus:<br>• oil temperature<br>• boost pressure<br>• battery voltage<br>• intake air temperature<br>• fuel level (in litres) ⁴ | ✅ | fuel consumption; many values at once become slow | 1x CAN + KKL USB cable | **Low:** as above, plus plug the K-Line cable into the OBD port; no further changes to the wiring |
| **Infotainment CAN + drivetrain CAN** | Infotainment CAN values, plus:<br>• oil temperature<br>• fuel level<br>• fuel consumption<br>• torque<br>• accelerator pedal<br>• intake air temperature<br>• fast, by listening only | ✅ | boost pressure, battery voltage | 2x CAN | **Higher:** as above, plus tap the drivetrain CAN at the instrument cluster connector (on the 2001 A4 B6 it is not on the OBD port) |
| **All three** | • everything combined, for example for a virtual cockpit<br>• K-Line only for boost pressure and battery voltage<br>• the rest via CAN | ✅ | – | 2x CAN + KKL USB cable | **Highest:** tap both CAN buses and plug the K-Line cable into the OBD port |
| **Without infotainment CAN**<br>(only K-Line and/or drivetrain CAN) | • only read values, for example for gauges on a separate display | ❌ | FIS display, control with the RNS-E buttons | KKL USB cable and/or 1x CAN | **Low to higher:** plug the K-Line cable into the OBD port and/or tap the drivetrain CAN |

**FIS display:** showing anything in the FIS always requires the infotainment CAN, both for the top 2 lines and for the center area. K-Line and drivetrain CAN only supply additional values.

**In short:** the drivetrain CAN is enough for oil temperature. Boost pressure and battery voltage need the K-Line.

**Recommendation:** infotainment CAN + K-Line is the cheapest and safest way to get additional values:

- **Cheap:** no dual CAN HAT and no second CAN HAT needed. A K-Line cable (KKL, USB) such as the Autodia K409 does not cost much.
- **Safe:** the cable plugs into the OBD port, the drivetrain CAN is not tapped. A wiring or configuration mistake therefore cannot disturb the communication between engine, ABS and ESP there. Only read measuring values via K-Line, do not code or adapt anything.

## Comparison

|  | Bitrate | Fastest update | Updates per second | Frames per second (whole bus) | Receiving |
|---|---|---|---|---|---|
| **Infotainment CAN** | 100 kbit/s | 100 ms | 10x | approx. 100 | passive, several values at once |
| **Drivetrain CAN** | 500 kbit/s | 10 ms | 100x | approx. 990 | passive, several values at once |
| **K-Line** | 10.4 kbaud | approx. 70 ms | approx. 14x in total ³ | – | request and response, one control unit at a time |

**Examples:** speed arrives 10x per second on the infotainment CAN and 50x on the drivetrain CAN; RPM 10x and 100x. Oil temperature, outside temperature and odometer arrive 5x per second on the drivetrain CAN.

## Available values

- ✅ available, read on this car
- 🟡 sent on the bus or present in the measuring block, but not yet confirmed on the car
- ❔ control unit answers, value not checked yet
- ❌ not available or not found

The small text is the source: CAN ID, or for K-Line `control unit: measuring block` (01 engine, 03 ABS/ESP, 17 instrument cluster).

| Value | Infotainment CAN | Drivetrain CAN | K-Line |
|---|---|---|---|
| **Infotainment** | | | |
| RNS-E buttons and rotary knob | ✅ <sub>0x461</sub> | ❌ | ❌ |
| RNS-E TV mode | ✅ <sub>0x661</sub> | ❌ | ❌ |
| FIS top 2 lines, radio + phone | ✅ <sub>0x261–0x267</sub> | ❌ | ❌ |
| FIS center area | ✅ <sub>0x6C0, 0x6C1</sub> | ❌ | ❌ |
| &nbsp; | | | |
| **Driving** | | | |
| ⭐ **Speed** | ✅ <sub>0x351</sub> | ✅ <sub>0x1A0, 0x320 ¹</sub> | ✅ <sub>01: 001/005 ¹</sub> |
| Engine RPM | ✅ <sub>0x353</sub> | ✅ <sub>0x280</sub> | ✅ <sub>01: 001</sub> |
| Engine torque | ❌ | ✅ <sub>0x280 + 0x288</sub> | 🟡 <sub>01: 120</sub> |
| Accelerator pedal | ❌ | ✅ <sub>0x380</sub> | ✅ <sub>01: 062</sub> |
| Throttle valve | ❌ | ✅ <sub>0x380</sub> | ✅ <sub>01: 062</sub> |
| Steering angle | ❌ | 🟡 <sub>0x0C2</sub> | ❔ <sub>03</sub> |
| Cruise control state + set speed | ❌ | 🟡 <sub>0x288</sub> | 🟡 <sub>01: 066</sub> |
| Reverse gear | ✅ <sub>0x351</sub> | ❌ | ❌ |
| Distance pulses | ✅ <sub>0x351</sub> | 🟡 <sub>0x5A0</sub> | ❌ |
| &nbsp; | | | |
| **Temperatures and fluids** | | | |
| ⭐ **Coolant temperature** | ✅ <sub>0x353</sub> | ✅ <sub>0x288, 0x420</sub> | ✅ <sub>01: 004</sub> |
| ⭐ **Oil temperature** | ❌ | ✅ <sub>0x420</sub> | ✅ <sub>01: 007</sub> |
| ⭐ **Intake air temperature** | ❌ | ✅ <sub>0x380</sub> | ✅ <sub>01: 004</sub> |
| Outside temperature | ✅ <sub>0x351</sub> | ✅ <sub>0x420</sub> | ✅ <sub>17: 002</sub> |
| Fuel level | ❌ | ✅ <sub>0x320</sub> | ✅ <sub>17: 004</sub> |
| Fuel consumption | ❌ | ✅ <sub>0x480</sub> | ❌ |
| &nbsp; | | | |
| **Engine and electrics** | | | |
| Battery voltage | ❌ | ❌ | ✅ <sub>01: 004</sub> |
| ⭐ **Boost pressure, actual + specified** | ❌ | ❌ | ✅ <sub>01: 115</sub> |
| Ambient air pressure | ❌ | 🟡 <sub>0x588 ²</sub> | ✅ <sub>01: 113</sub> |
| Air mass, injection time, ignition angle | ❌ | ❌ | ✅ <sub>01: 002/003</sub> |
| Fuel trims (lambda adaptation) | ❌ | ❌ | ✅ <sub>01: 032</sub> |
| Fault codes | ❌ | ❌ | ✅ |
| &nbsp; | | | |
| **Body and instrument cluster** | | | |
| Odometer | ❌ | ✅ <sub>0x520</sub> | ✅ <sub>17: 002</sub> |
| Time | ✅ <sub>0x623</sub> | ❌ | ✅ <sub>17: 001</sub> |
| Date | ✅ <sub>0x623</sub> | ❌ | ❌ |
| VIN | ✅ <sub>0x65F</sub> | ✅ <sub>0x5D2</sub> | ✅ <sub>01: 081</sub> |
| Ignition / key state | ✅ <sub>0x271</sub> | ❌ | ❌ |
| Driver door | ✅ <sub>0x621, 0x627</sub> | 🟡 <sub>0x320</sub> | ❌ |
| Hood | ✅ <sub>0x621</sub> | ❌ | ❌ |
| Turn signals | ❌ | 🟡 <sub>0x320</sub> | ❌ |
| Dimming / lighting (58d, 58s) | ✅ <sub>0x635</sub> | 🟡 <sub>0x420</sub> | ✅ <sub>17: 003</sub> |

¹ Only read at 0 km/h so far; not yet compared while driving.  
² Sent as an altitude correction factor, not as a pressure.  
³ Measured on the engine control unit. The more measuring blocks are read, the less often each one is updated (3 blocks in turn: approx. 4.7x per second each). The instrument cluster was not measured.  
⁴ Comes from the instrument cluster, the other values from the engine control unit. While the fuel level is being read, the engine values are missing for approx. 6 s. Read it only occasionally, for example at startup and at idle.  

**K-Line:** only one tester may send at a time. If a FIS-Control or VCDS is connected, do not send your own requests.

**Drivetrain CAN:** listen only, do not send.
