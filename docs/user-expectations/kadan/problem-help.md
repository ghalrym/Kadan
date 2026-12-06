# Getting help with a problem

**Service:** Kadan (the desktop app's interface, with [Tasks](work.md) doing the fixing).

When something goes wrong, Kadan shows one plain sentence about it, such as "Can't connect to Kadan." The service's own words sit behind a collapsed **Details**. Kadan never shows error codes or status numbers to people.

## Help

Opening **Details** shows the service's message in a box with a **Help** button beside it.

- Choosing **Help** opens a new task with the message box already filled in. The request quotes what Kadan said and the details, says where to look (Kadan's recent service logs, which the desktop app adds to the request when it can read them, and **Settings › Advanced › Logs** for the full list), and asks the agent to find what is going wrong, explain it in plain words, and fix it if it can.
- The new task uses the coding tool and AI model picker as usual, so people can pick any coding tool that is working on this computer. Nothing is sent until they choose **Send**, and they can edit the request first.
- The request asks the agent to check before changing anything outside Kadan.
- If the desktop app can't read its logs, the task still opens with the problem quoted.
- Pages outside the desktop app that can't start a task (such as the browser-only Kadan Server pages) keep a **Copy** button in place of **Help**, so the details can be pasted elsewhere.

## Where problems appear

On a screen that shows only the problem, such as "Can't connect to Kadan.", the sentence, **Try again** and **Details** sit together in the middle of the window, and the opened details stay centered under the sentence.
