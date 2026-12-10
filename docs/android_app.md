# PayShield Android app (guide, Phase 7.2)

A Kotlin app that checks a UPI payment **before the PIN** and warns about risky bank SMS and collect requests.
It talks to the FastAPI backend (`/api/precheck`, `/api/analyze-sms`, `/api/report-vpa`,
`/api/predictions/{id}/action`) and needs no extra libraries apart from AndroidX, Material and Google's code scanner.

Code: `android/` (package `com.payshield.app`, min Android 7.0, target Android 15).

## What it does (guide 7.2 a-e)
| Guide step | In the app | File |
|---|---|---|
| a) `upi://` links | The app is registered for `upi://pay`. A tapped payment link opens the check screen, which calls `/api/precheck` (channel `link`) and shows level, score, fraud type, top 3 reasons and advice. **Don't pay** / **Pay anyway** / **Report this payee**. Continuing forwards the same link to a UPI app with an explicit package, so it never loops back. | `PayCheckActivity.kt`, `UpiLink.kt` |
| b) QR codes | **Scan QR code** uses Google's code scanner (Play services, no camera permission). A UPI QR code holds the same `upi://pay?...` text, so it goes through the same check (channel `qr`). A code without an amount asks for one first. | `MainActivity.kt` |
| c) Collect requests | A notification listener reads notifications that contain request wording, a UPI id and an amount ("X has requested Rs 5,000"), checks the requester with channel `collect`, and posts a warning if Medium or High. The user grants notification access once. | `CollectListener.kt` |
| d) SMS | A receiver for incoming SMS sends bank / UPI-looking messages to `/api/analyze-sms`; Medium or High gives a warning notification; tapping it opens the full card. Install the APK directly: Google Play restricts SMS permissions. | `SmsReceiver.kt` |
| e) Fail open | A check that does not answer within 1.5 s (or no connection) shows **"Couldn't verify this payment. Be careful..."** and still lets the user continue. | `Api.kt`, `PayCheckActivity.kt` |

Also: a typed payment (payee + amount) and a pasted SMS can be checked from the home screen; advice can be shown
in Hindi (Settings); every user action (cancelled / paid anyway / reported) is sent back and stored with the
prediction, which is what the retraining loop and the playbook-effectiveness numbers use.

## Build
Android Studio: open the `android/` folder and press Run. From a terminal (Android Studio's JDK):

```powershell
cd android
$env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"
.\gradlew.bat assembleDebug
```

The APK is `android/app/build/outputs/apk/debug/app-debug.apk`. `local.properties` (SDK path) is created by
Android Studio and is not committed.

## Run the demo
1. Start the backend so the phone can reach it:
   - emulator: `uvicorn main:app --port 8000` (the app's default server `http://10.0.2.2:8000` is the computer)
   - real phone on the same Wi-Fi: `uvicorn main:app --host 0.0.0.0 --port 8000`, then in the app's Settings set the
     server to `http://<computer's Wi-Fi IP>:8000`
2. Install: `adb install -r android/app/build/outputs/apk/debug/app-debug.apk`
3. In the app: **Allow SMS checks**, **Allow collect-request checks**, **Allow warnings**.
4. The default user `U0465` / device `D0465` come from the v3 dataset, so the server has their payment history.

Test payments (also as QR codes in `docs/images/demo_qr_*.png`, scan them from a screen):

| QR / link | Expected |
|---|---|
| `upi://pay?pa=gurpreet_7501@ybl&pn=Gurpreet&am=14728` (`demo_qr_fraud.png`) | High, mule network (C8) |
| `upi://pay?pa=deepa.1482@okicici&pn=Deepa&am=21293.43` (`demo_qr_mule.png`) | High, mule network (C8) |
| `upi://pay?pa=jiomart@icici&pn=JioMart&am=359.33` (`demo_qr_safe.png`) | Low |

Without a camera, the same checks from a terminal (emulator or phone over USB):

```powershell
adb shell "am start -a android.intent.action.VIEW -d 'upi://pay?pa=deepa.1482@okicici&pn=Deepa&am=21293.43'"
```

```powershell
adb emu sms send 5556 "Your SBI account will be blocked today. Update KYC at http://sbi-kyc-verify.in or call 9876543210."
```

```powershell
adb shell "cmd notification post -S bigtext -t 'Payment request' req1 'rahul.4086@okhdfcbank has requested Rs 26,213 from you.'"
```

Every check also appears on the dashboard's live alerts page (WebSocket `/ws/alerts`) when it is Medium or higher.

## Checked on the emulator (Pixel 7a, Android 16, backend on v3)
| Test | Result |
|---|---|
| Payment link to a mule account (`deepa.1482@okicici`, Rs 21,293) | High 0.96, Mule network (C8), 3 reasons, advice |
| Same flow with the QR channel (`gurpreet_7501@ybl`) | High 0.96, C8, advice in Hindi |
| Everyday payment (`zomato@hdfcbank`, Rs 262) | Low 0.02, "Nothing unusual" |
| Report this payee | payee reputation 1.0 -> 0.85, report count 1 |
| Don't pay | stored as `user_action: cancelled` |
| Phishing SMS sent to the emulator | "High risk message" notification within seconds; card: Phishing / KYC (C3) |
| Collect-request notification | "High risk collect request" warning |
| Backend stopped | "Couldn't verify this payment...", payment can still continue |
| QR scanner | opens (Google code scanner) |

Screenshots: `docs/images/app_*.png`.

## Limits
- Payment links and QR codes are checked before the PIN; payments started inside another UPI app without a link
  are not seen (Android does not let one app read another app's payment screen).
- The collect-request listener depends on the wording of each UPI app's notifications; it looks for request words,
  a UPI id and an amount, so new wordings may need a new pattern in `TextScan` (`UpiLink.kt`).
- Plain HTTP is allowed for the local demo backend (`network_security_config.xml`); a real deployment would use
  HTTPS only.

## Real-phone test (open)
Status on 10 Dec 2026: **not run yet.** The laptop used for the latency and load tests has no Android SDK, `adb`
or Android Studio, so the APK could not be built or installed there. Fill this table on a real phone; put
screenshots in `docs/images/phone_*.png`.

Setup: backend with `..\venv312\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000` (allow it through
Windows Firewall on private networks); phone on the same Wi-Fi; in the app's Settings set the server to
`http://<laptop Wi-Fi IP>:8000` (`ipconfig` -> "Wireless LAN adapter Wi-Fi" -> IPv4); the home screen should say
"Connected · data v3".

Phone model / Android version: ____________________ · UPI apps installed: ____________________

| # | Test | Expected | Pass / fail | Notes |
|---|---|---|---|---|
| 1 | Open `upi://pay?pa=deepa.1482@okicici&pn=Deepa&am=21293.43` (e.g. from a note or chat) | check screen, High, Mule network (C8), 3 reasons, advice | | |
| 2 | Scan `docs/images/demo_qr_fraud.png` from the laptop screen | High, C8 | | |
| 3 | Scan `docs/images/demo_qr_safe.png` | Low | | |
| 4 | Scan a real shop QR code without an amount | asks for the amount, then checks | | |
| 5 | Real bank SMS format: forward / receive a real debit SMS from your bank | Low or no warning | | |
| 6 | Phishing SMS (send from a second phone): "Your SBI account will be blocked today. Update KYC at http://sbi-kyc-verify.in" | "High risk message" notification, card: Phishing / KYC (C3) | | |
| 7 | Collect request: ask a friend to send a small collect request in GPay / PhonePe | warning notification if Medium / High; note the exact notification wording | | |
| 8 | **Report this payee** on test 1 | dashboard / `/api/entity/deepa.1482@okicici/risk` shows one more report | | |
| 9 | **Don't pay** on test 1 | stored as `user_action: cancelled` (History page) | | |
| 10 | Settings -> Advice in Hindi, repeat test 2 | advice in Hindi | | |
| 11 | Stop the backend (Ctrl+C), repeat test 1 | "Couldn't verify this payment..." within ~1.5-3 s; Pay anyway still works | | |
| 12 | **Pay anyway** on test 3 with a real UPI app (GPay / PhonePe / Paytm) | UPI app opens with payee `jiomart@icici` and Rs 359.33 filled in; **stop before the PIN** | | |
| 13 | Pay anyway on test 4 (typed amount) | UPI app opens; check whether the typed amount is filled in (see bug 2 below) | | |

### Found by reading the code (10 Dec 2026), for Ritesh to check on the phone
1. **Fail-open can take about 3 s, not 1.5 s.** `Api.open()` sets `connectTimeout` and `readTimeout` to 1.5 s
   each, so a server that accepts the connection slowly and then answers slowly holds the check for up to ~3 s.
   One overall deadline (e.g. a `Future.get(1500 ms)` around the call) would match the documented 1.5 s.
2. **Typed amount is not passed on.** For a QR code or link without an amount, the app asks for the amount and checks
   that amount, but **Pay anyway** forwards the original link (`l.uri`) without `am`, so the UPI app opens with an
   empty amount and the user may pay a different amount than the one checked.
3. **Checks use "now" and no UPI app name.** `precheck()` sends no `timestamp` and `app = null`. The v3 history
   ends on 27 Sep 2026, so every phone check sees months since the user's last payment (known issue 4), and
   the app features are all 0. Both shift the score away from the replayed results in the table above.
4. To check on the phone: some UPI apps refuse payments to personal UPI ids that arrive through an external
   `upi://` link (a security block in the UPI app, not in this app). Note which apps do this in test 12.
