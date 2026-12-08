# Security and remote access

Kadan protects remote access with a single Kadan password while keeping local use on the computer running Kadan automatic.

## Signing in from other devices

**Kadan** and **Tsuchi** manage your Kadan password and remote sign-ins:

- **Local use stays seamless:** Opening Kadan on the computer that runs it never asks for a password.
- **Local coding tools when offline:** In the desktop app, if another computer running Kadan is offline—or if you choose **Continue to Tasks** on the sign-in screen—you can still use external coding tools on this computer locally. Your Kadan agent, chats, memories, files, remote sync, and all browser access from other devices still strictly require signing in with your Kadan password.
- **Other devices are blocked until set up:** Before you create a Kadan password, requests from any other device, browser, or network address are rejected. Their sign-in screen displays **Create a Kadan password first**, directs you to **Settings → Access from other devices** on the computer running Kadan, and refreshes automatically once the password is set (**Check now** checks right away).
- **Creating a password:** On the computer running Kadan, create your Kadan password as the first step of **Settings → Access from other devices**. Passwords must be at least 8 characters long and cannot be only spaces.
- **Changing your password:** Manage your password under **Manage**. Changing it from another device requires your current password; on the computer running Kadan, you can change it directly. By default, changing the password signs out other devices (**Sign out all other devices**).
- **Turning off remote access:** On the computer running Kadan, **Turn off access from other devices** asks for confirmation, then deletes the Kadan password, signs out every other device, and blocks remote access until you create a new password.
- **Signed-in devices:** Signed-in devices stay signed in across reloads and appear under **Manage → Signed-in devices** with their name and last activity. You can sign out individual devices or all of them at once (**Sign out all devices** locally, or **Sign out other devices** remotely). Sign-out takes effect immediately.
- **Connected computers for Work:** When another computer signs in using **Another computer** (under **Where should Kadan run?**) over your local network or private Tailscale network, Kadan saves a Work sign-in so that computer reconnects automatically after restarting the app. Choose **Disconnect** in **Settings → Computers & folders** to end that sign-in immediately and take the computer offline while keeping its saved tasks. Turning off access from other devices—or changing your password with **Sign out all other devices** checked—also disconnects these computers until you sign in on them again.
- **Sign-in protection:** Repeated wrong passwords are temporarily slowed down, and the sign-in screen asks you to wait a few minutes before retrying.
- **Approving outside apps:** Approving an outside app on the Group Chat approval screen requires signing in with your Kadan password when done from another device, and shows where the app will return before you approve. Connected agents use their own sign-ins for Group Chat, their private chat with you, and the Work actions available through that connection.
- **Public internet isolation for Group Chat:** Selecting **My devices and apps I connect** exposes only the Group Chat connection and its discovery/approval endpoints on the public internet. Outside agents access Work only through a signed-in Group Chat connection. The rest of Kadan's interface, Work UI, [Sites](kadan/sites.md), storage, and AI models remain unreachable at the public address—even if you sign in with your Kadan password in a browser. You can still use Kadan locally or sign in from your own devices.
- **Private Sites isolation:** [Sites](kadan/sites.md) remain strictly private on your local network or private Tailscale network and are never published on the public internet (even when **My devices and apps I connect** is enabled). Remote access to a site requires your Kadan password, and each site runs isolated in its own sandbox so it cannot read or modify Kadan's settings, chats, memories, files, or other sites. Signing out a device, changing your password (with **Sign out all other devices**), or turning off access from other devices ends remote site access immediately.
- **Abuse protection and immediate cut-off:** Repeated failed attempts, invalid sign-in requests, and oversized requests at the public Group Chat endpoint are rejected or rate-limited with plain-language errors. Pausing an outside agent, replacing its connection code, or disconnecting it immediately ends its active sign-ins and any pending approvals.

## Setting up access from other devices

Open **Settings → Access from other devices** in the desktop app on the computer running Kadan for a guided setup that lets you reach Kadan from your phone or another computer—and optionally lets outside apps join Group Chat.

- **One step at a time:** The top status shows **Off**, **Not finished**, or **On**. Only the active step appears ("Step 1 of 4", etc.) with one main action; completed steps collapse to a checked line, and upcoming steps stay hidden until it's their turn. The four steps are:
  1. **Create a Kadan password**
  2. **Install Tailscale**
  3. **Sign in to Tailscale**
  4. **Choose who can reach Kadan**
- **Password comes first:** Your Kadan password is always step 1 so Kadan is never shared unprotected. If Tailscale sharing is already active without a password, setup asks you to create one before anything else.
- **Automatic detection:** Kadan checks automatically whether Tailscale is installed (on Windows and Linux), whether it is running and signed in, and which sharing mode is active. While you install or sign in, Kadan rechecks every few seconds and whenever you return to the window (**Check now** checks immediately).
- **Guided install and sign-in:** If Tailscale isn't installed, **Download Tailscale** opens the download for your operating system. If sign-in is needed, **Sign in to Tailscale** opens Tailscale's browser sign-in page and setup advances automatically once sign-in finishes.
- **Two clear sharing choices:** Step 4 asks who can reach Kadan:
  - **My devices only:** Only devices signed in to your Tailscale account can reach Kadan, and they still sign in with your Kadan password.
  - **My devices and apps I connect:** Also lets outside apps you approve (such as ChatGPT) join Group Chat over the public internet, while your chats, files, sites, and settings stay private to your own devices and Kadan password.
  Choose **Turn on** to apply. Later, switch anytime under **Manage → Who can reach Kadan**, or choose **Stop sharing** to turn Tailscale sharing off.
- **Your Kadan address:** Once your password is set, the page shows **Your Kadan address** with **Copy** and tells you how to use it: open it in a browser on your phone, or on another computer open Kadan, pick **Another computer** under **Where should Kadan run?**, and paste it into **Address from the other computer**. When Tailscale sharing is off, this shows the address for devices on your local network.
- **Connecting a phone with a QR code:** Once your password is set, **Connect a phone** offers **Show QR code** to create a single-use pairing code that expires after 5 minutes. Pointing your phone’s camera at the QR code (or pasting the pairing link in the Kadan phone app) connects and signs in without typing an address or password. Signed-in phones appear under **Manage → Signed-in devices** (for example, **Kadan on iPhone** or **Kadan on Android**) and can be signed out individually at any time. Changing your password (with **Sign out all other devices** checked) or turning off access from other devices invalidates pending pairing codes and signs out phones immediately.
- **Connecting ChatGPT:** Once your password is set and **My devices and apps I connect** is enabled, [Group Chat](kadan/group-chat.md#connecting-and-managing-outside-agents) displays the address and walks you through adding ChatGPT. Arriving from Group Chat preselects **My devices and apps I connect** and shows a **Back to Group Chat** button.
- **Problems and recovery:** If Tailscale isn't running, is paused, is waiting for approval, or can't be checked, the step explains what's wrong in plain words with the button to fix it (such as **Open Tailscale** or **Turn on Tailscale**), keeping technical details under **Details**. If a one-time Tailscale account setting is required, setup offers **Open Tailscale settings** and **Try again**. If another app already uses that computer's Tailscale address, Kadan warns before taking it over.
- **Viewing from another device:** From another device or a connected Kadan app, you can still view status and your Kadan address, change your password, inspect signed-in devices, and sign out—while setup steps note that initial setup must be completed on the computer running Kadan.

## Worker keys and operator responsibility

- Hikari workers use a configurable worker key (defaulting to `insecure-api-key` for local use). If you expose worker endpoints across untrusted networks, replace the default key.
- Your Kadan password protects Kadan's interface and service APIs from unauthorized remote access, but you remain responsible for securing the host computer, operating system accounts, and network transport (such as using HTTPS or a private tunnel when accessing Kadan over the internet).
- Kadan is built for personal, single-owner use rather than multi-user accounts or enterprise isolation.
