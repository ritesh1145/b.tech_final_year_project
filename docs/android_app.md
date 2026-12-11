# PayShield Android app (guide, Phase 7.2)

A Kotlin app that checks a UPI payment **before the PIN** and warns about risky bank SMS and collect requests.
It talks to the FastAPI backend (`/api/auth/*`, `/api/precheck`, `/api/analyze-sms`, `/api/report-vpa`,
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

## Sign-in (11 Dec 2026)
The app opens on a **sign-in screen** (`LoginActivity.kt`): server address, email and password, or *Create an
account* (name, repeated password, UPI user id). The server's token, email, name and role are kept in `Prefs`;
`Api` sends `Authorization: Bearer <token>` with every call. A 401 on a check means "sign in again". The home
screen shows the account and role with a **Sign out** button (ends the session on the server too). Saving Settings
also sends the UPI user id and device id to the account (`POST /api/auth/me`), because the server checks a normal
user's payments as their own UPI user id. Background SMS and collect-request checks run only when signed in.
Not yet tested on a phone (the APK built on 11 Dec 2026).

Every check is scored on the server, so changes to the models (for example the SMS checker v2, 11 Dec 2026),
rules, advice and dashboard reach the installed app once the backend restarts; only changes in `android/` need a
new APK.

## Build
Android Studio: open the `android/` folder and press Run. From a terminal, Gradle 8.14 needs **Java 17** (Android
Studio's own Java 25 is too new for it). A portable Temurin JDK 17 is unpacked in `android/.jdk` (git-ignored):

```powershell
cd android
$env:JAVA_HOME = (Get-ChildItem .jdk -Directory)[0].FullName
.\gradlew.bat assembleDebug
```
The first build took about 6 minutes (downloads), later builds about 40 s.

The APK is `android/app/build/outputs/apk/debug/app-debug.apk`. `local.properties` (SDK path) is created by
Android Studio and is not committed.

## Dashboard inside the app
The home screen's **Open dashboard** button shows the web dashboard (Analyze, Live alerts, History, Review queue,
Graph view, Trends & models, as the account's role allows) in the app, loaded from the server address in
Settings and already signed in (the token is passed in the URL fragment, which the browser never sends to the server). The backend serves the built
dashboard on the same port as the API, so build it once (and again after every change in `frontend/`):
`npm run build` in `frontend/`. Then `http://<laptop-ip>:8000/` also works in any phone browser.

## Run the demo
1. Start the backend so the phone can reach it:
   - emulator: `uvicorn main:app --port 8000` (the app's default server `http://10.0.2.2:8000` is the computer)
   - real phone on the same Wi-Fi: `uvicorn main:app --host 0.0.0.0 --port 8000`, then in the app's Settings set the
     server to `http://<computer's Wi-Fi IP>:8000`
2. Install: `adb install -r android/app/build/outputs/apk/debug/app-debug.apk` (or copy the APK to the phone and
   open it; allow installs from that source)
3. Sign in (or create an account) with the server address from step 1.
4. In the app: **Allow SMS checks**, **Allow collect-request checks**, **Allow warnings**.
5. The default user `U0465` / device `D0465` come from the v3 dataset, so the server has their payment history.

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

## What the app sends with a check
`POST /api/precheck` body: `user_id`, `device_id` (Settings), `payee_vpa`, `payee_name`, `amount`, `channel`
(`link` / `qr` / `collect` / `manual`), the link's note `tn` as `text`, and **`app`**: the UPI app the payment will be
made with, as one of the six names the model was trained on (`GPay`, `PhonePe`, `Paytm`, `BHIM`, `AmazonPay`, `Cred`;
`a_app_*` features, `APPS` in `ml/features/build_features.py`). It is chosen in this order (`UpiApps.kt`):

1. the app picked in **Settings -> UPI app you pay with**;
2. otherwise the app the user picked under **Pay anyway** last time (saved when the payment is forwarded);
3. otherwise the only known UPI app installed on the phone;
4. otherwise `GPay`.

For a collect request the app is the UPI app that showed the notification (its package name), if it is one of
the six. No timestamp is sent, so the server uses "now" (see known issue 4 in `docs/project_status.md`).

## Checked on the emulator (11 Dec 2026, Pixel 7a emulator, Android 16, backend v3 with the live GraphSAGE fusion)
Backend on the same laptop (`STORAGE=memory`, in-memory feature store), APK built from the current code.
Scores are the fused XGBoost + GraphSAGE scores; they depend on what was checked earlier in the same session,
because every check is written to the live feature store (see "Found while testing" below).

| # | Test | Result |
|---|---|---|
| 1 | Payment link to a mule account (`deepa.1482@okicici`, Rs 21,293.43) | pass: High 0.98, Mule network (C8), reasons, advice; sent `app=GPay`, `a_channel_link=1` |
| 2 | QR channel (`gurpreet_7501@ybl`, Rs 14,728) | pass: High 0.86, Account takeover (C6) (C8 on 10 Dec before the fusion) |
| 3 | Everyday payment (`jiomart@icici`, Rs 359.33) | pass: Low 0.02, "Nothing unusual" |
| 4 | Shop QR without an amount (`pa`, `pn`, `mc`, `tr`, `tn`, `cu`, no `am`) | pass: asks for the amount, checks Rs 450 |
| 5 | **Pay anyway** with a UPI app installed (a test app registered for `upi://pay`) | pass: the UPI app receives `upi://pay?pa=shop.sharma%40okaxis&pn=Sharma%20Kirana&mc=5411&tr=QRT9902&tn=Groceries%20%26%20milk&cu=INR&am=450.00`: every field kept, typed amount added, URL-encoded; `last_app` saved |
| 6 | Phishing SMS sent to the emulator | pass: "High risk message" notification; Phishing / KYC (C3), 0.997 |
| 7 | Collect-request notification (`rahul.4086@okhdfcbank`, Rs 26,213) | pass: "High risk collect request" warning; Collect-request scam (C1), 0.86 |
| 8 | Report this payee | pass: reputation 1.0 -> 0.85, reports 0 -> 1 |
| 9 | Don't pay | pass: stored as `user_action: cancelled` |
| 10 | Advice in Hindi | pass |
| 11 | Server not running (nothing on the port) | pass: "Couldn't verify this payment...", Continue still works |
| 12 | Server that accepts the connection and answers one byte every 0.5 s | pass: "Couldn't verify" shown 2.1 s after the launch command (both runs; includes opening the screen). The old code (`connectTimeout` + `readTimeout`) was still waiting after 10.4 s: each byte restarts the read timeout, so it could wait for ever |
| 13 | Settings -> UPI app = PhonePe | pass: next check sends `a_app_PhonePe=1` |
| 14 | QR scanner | opens (Google code scanner; checked 10 Dec) |

Screenshots: `docs/images/app_*.png`.

## Limits
- Payment links and QR codes are checked before the PIN; payments started inside another UPI app without a link
  are not seen (Android does not let one app read another app's payment screen).
- The collect-request listener depends on the wording of each UPI app's notifications; it looks for request words,
  a UPI id and an amount, so new wordings may need a new pattern in `TextScan` (`UpiLink.kt`).
- Plain HTTP is allowed for the local demo backend (`network_security_config.xml`); a real deployment would use
  HTTPS only.

## Real-phone test (11 Dec 2026, partly done)
Run by Ritesh on 11 Dec 2026, about 18:00-18:20 IST, with the APK built from the code below (debug build).
**Phone: OPPO A78 (CPH2565), Android 15 (API 35)**, ColorOS. UPI apps installed: GPay, PhonePe, Paytm, Amazon Pay,
CRED, plus a bank app (iMobile). Backend on the laptop: `uvicorn main:app --host 0.0.0.0 --port 8000`, config
`config_v3.yaml`, in-memory storage and feature store, live GraphSAGE fusion on. The laptop was connected to the
phone's mobile hotspot (phone 10.152.237.119, laptop 10.152.237.143); the app's server was set to
`http://10.152.237.143:8000`. Links were opened with `adb shell am start -a android.intent.action.VIEW -d 'upi://pay?...'`
(the same intent a tapped link sends); everything else was done on the phone's screen.

Setup notes for OPPO / ColorOS: turn on Developer options -> **USB debugging** and **Install via USB**, set the USB
mode to *File transfer* (not USB tethering), and accept "Allow USB debugging?". `adb shell pm grant` is refused on
this phone, so the SMS and notification permissions must be allowed in the app (or in Settings -> Apps).

| # | Test | Expected | Result | Notes |
|---|---|---|---|---|
| 1 | Open `upi://pay?pa=deepa.1482@okicici&pn=Deepa&am=21293.43` | High, Mule network (C8), reasons, advice | **pass** | High 0.98, C8; 2 reasons shown ("Amount Rs 21,293", "2 different people have paid this payee") and advice (`images/phone_link_high.png`) |
| 2 | Scan `docs/images/demo_qr_fraud.png` from the laptop screen | High, C8 | **not done** | skipped |
| 3 | Scan `docs/images/demo_qr_safe.png` | Low | **not done** | skipped |
| 4 | Scan a real QR code without an amount | asks for the amount, then checks | **pass (first half)** | the scanner read a real personal UPI QR code and the app asked "How much are you paying ...?"; the check after the amount was not run on that code (the same amount flow passed in test 13) |
| 5 | Real bank SMS | Low or no warning | **not done** | the SMS permission was not granted on the phone |
| 6 | Phishing SMS from a second phone | "High risk message" notification, C3 | **not done** (background) | not sent. The same text pasted into the app's *Check SMS* box: High 1.00, Phishing / KYC (C3), 3 reasons, Hindi advice (`images/phone_sms_check.png`) |
| 7 | Real collect request | warning if Medium / High; note the notification wording | **not done** | no collect request was sent, so the UPI apps' notification wording is still unknown and `TextScan` is unchanged. The notification-listener permission was granted |
| 8 | **Report this payee** | one more report | **pass** | done on `gurpreet_7501@ybl` (High 0.86, C8): reputation 1.0 -> 0.85, reports 0 -> 1 |
| 9 | **Don't pay** on test 1 | `user_action: cancelled` | **pass** | stored as `cancelled` |
| 10 | Advice in Hindi | advice in Hindi | **pass** | Devanagari shown correctly (`images/phone_hindi.png`); this repeat check of test 1 came back C6 instead of C8 because the earlier checks were recorded in the live store (`project_status.md`, known issue 11, fixed afterwards: checks now enter the history only when the user pays) |
| 11 | Backend stopped, repeat a check | "Couldn't verify" within about 1.5 s; can continue | **pass** | "Couldn't verify this payment (The check took too long)" with *Continue without check* (`images/phone_fail_open.png`). It was already on the screenshot taken 1.6-2.6 s after the launch command, which includes the app's start; ColorOS blocks screen recording over adb, so a finer time could not be measured |
| 12 | **Pay anyway** with PhonePe / Paytm (`jiomart@icici`, Rs 359.33) | UPI app opens with payee and amount; stop before the PIN | **not checked** | the app's *Pay with* list offered CRED, GPay, iMobile, PhonePe, Paytm and Amazon Pay. PhonePe opened its login screen; Paytm asked for the phone's screen-lock PIN (app lock), which was not entered |
| 13 | Pay anyway on a link without an amount (typed Rs 450) with GPay | UPI app opens with the typed amount | **pass** | GPay showed UPI ID `jiomart@icici`, Rs 450.00 and the note "Groceries test" (`pa`, `am`, `tn` forwarded); left with Back, no payment. GPay blocks screenshots, so this was read from the screen text. The name GPay shows is the UPI ID's registered owner from the bank, not the `pn` of the link |

Not done and why: tests 2, 3, 5, 6 (background), 7 and 12 need actions on the phone (scanning the demo codes from
the laptop screen, allowing the SMS and notification permissions, a second phone or UPI account, unlocking PhonePe /
Paytm), which were skipped in this session.

### Found by reading the code (10 Dec 2026) - fixed 11 Dec 2026
1. **Fail-open could take much longer than 1.5 s - fixed.** `Api.open()` set `connectTimeout` and `readTimeout` to
   1.5 s each; a server that trickles its answer restarts the read timeout with every byte, so the check could hang
   (emulator test 12: still waiting after 10.4 s). `Api.precheck()` now runs the call in a thread and waits at most
   `CHECK_TIMEOUT_MS` (1.5 s) for the whole check (`Future.get`), then shows "Couldn't verify" and drops a late answer.
2. **Typed amount not passed on - fixed.** For a QR code or link without `am` the app used to forward a new link with
   only `pa`, `pn`, `am` and `cu`, dropping `tn` and merchant fields (`mc`, `tr`) that shop QR codes carry.
   `UpiLink.withAmount()` now keeps every field of the original link and adds the typed `am` (emulator test 5).
3. **No UPI app name - fixed** (see "What the app sends"). Checks still use "now" (known issue 4).
4. To check on the phone: some UPI apps refuse payments to personal UPI ids that arrive through an external
   `upi://` link (a security block in the UPI app, not in this app). Note which apps do this in test 12.

### Found while testing on the emulator (11 Dec 2026)
5. **"Pay anyway" could not see any UPI app on Android 11+ - fixed.** The manifest's `<queries>` asked only for the
   `upi` scheme; UPI apps register `upi://pay` (scheme and host), so the package-visibility filter hid them and the
   app always said "No UPI app is installed". `<queries>` now also lists `scheme="upi" host="pay"` (emulator test 5).
6. **A check counts as a payment in the live features even if the user does not pay** (backend, not the app):
   `/api/precheck` writes the payment into the feature store right after scoring. A second check to the same shop a
   minute later was High, Account takeover, because of "1 payment to this payee in the last hour" and "1 minute since
   your last payment". Replays and the end-to-end check send each payment once, so their numbers are not affected; a
   real app should write the payment only when it is made (or on `user_action: paid_anyway`).
7. Debug builds log financial-looking notifications and each collect check under the tag `PayShield`
   (`adb logcat -s PayShield`), so the exact wording of each UPI app's collect request can be read on a real phone;
   release builds log nothing.
