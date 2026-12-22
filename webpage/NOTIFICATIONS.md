# Security alert setup

Each user signs in with their own username and password. Face enrollment and
security alert contacts are scoped to that signed-in account. Add an email
address and an international-format phone number (for example,
`+919876543210`) and enroll the account owner's face (front + optional left/right
angles) on the **Profile** page.
Legacy face records that aren't linked to an account must be enrolled again;
the app won't guess which account owns a biometric record.

The app blocks the payment and attempts an email alert when it detects a spoof
or an unauthorized person whose face does not match the signed-in account's
enrolled face. To keep sender credentials separate, create a dedicated Gmail
account yourself, enable 2-Step Verification, and generate an App Password for
the app. The project cannot create or access a Gmail account on your behalf.
Enter your personal Gmail address as the recipient in the Profile page or as
`SECURITY_ALERT_RECIPIENT` below. The app never stores provider credentials in
the database or frontend code.

Create `webpage/.env` from `webpage/.env.example`, then configure Gmail SMTP:

```env
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USERNAME=your-sender@gmail.com
SMTP_PASSWORD=your-gmail-app-password
SMTP_FROM=your-sender@gmail.com
SECURITY_ALERT_RECIPIENT=your-mobile-email@gmail.com
```

`SMTP_USERNAME` and `SMTP_FROM` should be the dedicated sender Gmail account;
`SMTP_PASSWORD` must be its 16-character Google App Password, not its regular
password. Keep `.env` private and never paste these values into frontend code,
screenshots, or support requests.

On your phone, add the recipient Gmail account to the Gmail app and enable
notifications for that account (and for the inbox/important mail as desired).
Gmail's app settings and Android/iOS notification permissions control whether
the email produces a push notification; the app sends a regular security-alert
email and cannot override those device settings. A successful SMTP submission
means the sender's mail server accepted the message; it does not confirm that
the recipient inbox received it or that a phone notification appeared.

If a phone notification does not appear:

1. Sign in to Gmail on the web as the recipient and search for the sender
   address and `SECURITY ALERT`. Check **All Mail** and **Spam** as well as the
   Inbox. Confirm the recipient address shown in the Profile page.
2. If the email is visible on the web but not on the phone, confirm the Gmail
   app is showing the same recipient account, enable Gmail account/inbox
   notifications in Gmail settings, and allow notifications for Gmail in the
   phone's system settings. Also check Do Not Disturb/Focus.
3. If the message is not visible on the web, check the sender account's **Sent**
   folder and any Gmail delivery-failure notice. SMTP acceptance alone cannot
   establish final delivery.

Example PowerShell setup if you prefer environment variables:

```powershell
$env:SMTP_HOST = "smtp.gmail.com"
$env:SMTP_PORT = "587"
$env:SMTP_USERNAME = "your-sender@gmail.com"
$env:SMTP_PASSWORD = "your-gmail-app-password"
$env:SMTP_FROM = "your-sender@gmail.com"
$env:SECURITY_ALERT_RECIPIENT = "your-mobile-email@gmail.com"
```

Set the environment variables in `webpage/.env` (copy [webpage/.env.example](.env.example) to `webpage/.env` and fill in your values — `webpage/.env` is loaded automatically on startup and ignored by git) or in PowerShell before starting the server. Save your personal Gmail address in Profile, restart the server, and use **Send Test Alert Email** to verify delivery and phone notifications. Then test an unknown face and a spoof; each authentication attempt sends at most one alert, while a new attempt can generate its own alert.

Run the automated security and authentication tests from the project root:

```powershell
py -3 -m unittest discover -s webpage\tests -v
```
