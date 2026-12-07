# Install and use

Kadan is a single desktop application. To choose where Kadan runs, open **Settings → Computers & folders → Where Kadan runs** (the same controls also open in the **Where should Kadan run?** dialog from **Advanced** or when signing in). Two choices are available:

- **This computer *(default)*:** Kadan and its AI models run directly on this machine. Closing the window keeps Kadan running in the system tray so your agent and other devices can still reach it; choose **Quit Kadan** from the tray to stop it.
- **Another computer:** Kadan connects to an existing Kadan installation on another computer (such as a home desktop with a strong graphics card). Paste the address from that computer's **Settings → Access from other devices** into **Address from the other computer** and choose **Connect**. Kadan checks that the other computer responds before switching; if it can't be reached, it reports the problem with **Try again** and keeps your current setup. Connected computers are saved by name under **Saved computers** so you can switch back later. Sign in to make this computer and its folders available for [Work](kadan/work.md). When that other computer is turned off or unreachable, Kadan Desktop still opens straight to **Tasks** so external coding tools on this computer keep working and sync automatically once the other computer returns.

Switching takes effect immediately. Independently of where the server runs, every desktop computer also has a **Run a Kadan agent on this computer** switch in **Settings → Computers & folders** so you can run a local Kadan agent on each computer's own downloaded AI models—or turn it off on computers where you don't want an agent or model downloads (see [Kadan agents across your computers](kadan/network-agents.md)). All settings live on one [Settings](settings/overview.md) page, which is also accessible from a browser after signing in with your Kadan password. On the computer running Kadan, **Settings → Advanced** lets you start, stop, and restart Kadan (or stop and start **AI models** and **AI agent** independently under **Troubleshooting → Parts of Kadan**), configure startup switches, and (under **More options** and **Troubleshooting**) adjust network access, the data folder, and port, or inspect logs.

## Running in the background

When connected to another computer, closing the window keeps Kadan in the system tray by default. Once signed in, the tray status reads **Ready for tasks**. Choose **Open Kadan** to reopen the window, or **Quit Kadan** to stop tasks on this computer and take it offline. To quit automatically whenever you close the window, turn off **Keep this computer available when the window is closed** under **Settings → Computers & folders**.

Coding tools keep running while Kadan restarts, for example to install an update, both on the computer running Kadan and on connected computers. If Kadan closes unexpectedly, an active step finishes in the background, and reopening Kadan carries on from there. Nothing is left running for long: with Kadan closed, an idle computer stops after about a minute, an active step stops once it finishes, and a step that is still going after 30 minutes is stopped. **Quit Kadan** stops tasks right away. On the computer running Kadan, restarting Kadan still interrupts in-flight local AI replies (including **Inkling** steps) while the local AI service restarts.

Existing installations keep working as before: a computer running Kadan keeps running with its existing data, and a Kadan app pointed at another computer stays connected to it.

## Phone app (iOS & Android)

The Kadan mobile app connects directly to your existing Kadan computer so you can chat with your agents, join Group Chat, manage routines, browse Space, and start, supervise, or approve tasks running on your computers' coding tools. The phone app does not run AI models, a local agent, or local coding tools on the phone itself.

- **Connecting:** On the computer running Kadan, open **Settings → Access from other devices**, create a Kadan password (and turn on Tailscale sharing for away-from-home access), and select **Show QR code**. Point your phone's camera at the QR code—or paste the pairing link or address in the phone app—to connect and sign in.
- **Automatic switching between home Wi-Fi and Tailscale:** When paired via QR code with Tailscale sharing enabled, Kadan saves both your Tailscale address and local network address and connects over whichever one is reachable. Away from home, Tailscale must be turned on on your phone; if the computer cannot be reached, Kadan explains what to check and offers **Try again** and **Change computer**.
- **Switching computers & signing out:** Open **Settings → Computers & folders → Connected computer → Change** on your phone to switch to another Kadan computer or pair a new one. You can sign a phone out immediately from **Settings → Access from other devices → Manage → Signed-in devices**.

## AI models and hardware

Starting Kadan never downloads or runs AI models automatically. Open **Settings → AI models** to download the AI models you want; each download waits for you to start it.

On Windows, Kadan runs as a native desktop app and manages its own background services. Running AI models locally on Windows requires a compatible NVIDIA graphics card and downloaded models. On macOS, Kadan runs as a native desktop app and runs AI models locally using Apple Silicon (Metal) shared memory alongside downloaded models. A finished download confirms the files are complete and verified, though each individual request still requires enough available memory.

## Data folder, restarts, and backups

Kadan stores its settings, database, files, and downloaded AI models in one data folder. On the computer running Kadan, you can view its full location under **Details** or change it under **Settings → Advanced → More options**. Stopping or restarting Kadan preserves all saved data.

Upgrades and service restarts can interrupt active requests. Saved conversations and durable work recover according to each feature's rules, while in-flight inference cancels cleanly when Hikari restarts. Refresh saved state before retrying uncertain work.

Back up your data folder before replacing an installation or moving to a new computer. [Tsuchi backups](tsuchi/backup.md) preserve agent memory and files; AI models can always be re-downloaded from **Settings → AI models**. Kadan does not provide automatic cloud backup.

## Updates

Ask your agent anytime to check for Kadan updates or install an update for you. When a newer release is available, your agent lets you know and offers to install it.

If you confirm, Kadan downloads and verifies the update before restarting; if downloading or verification fails, nothing restarts and your current version keeps running. On supported desktop installations (Linux AppImage, Windows installer, and macOS app bundle), both Kadan on the computer running it and connected Kadan apps update and restart automatically while keeping all settings, chats, memories, files, and downloaded AI models. Installations that cannot self-update (such as manual package or developer builds) state that plainly so you can update them manually.
