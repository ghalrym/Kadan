import { useState } from "react";
import { Check, Copy, ExternalLink } from "lucide-react";
import { useServerAddress } from "./address";

function CopyAddress({ value }: { value: string }) {
  const [copied, setCopied] = useState(false);
  const [failed, setFailed] = useState(false);
  return (
    <div className="settings-copy">
      <code>{value}</code>
      <button type="button" className="button" aria-label="Copy address for other apps" onClick={() => {
        if (!navigator.clipboard?.writeText) {
          setFailed(true);
          return;
        }
        navigator.clipboard.writeText(value).then(() => {
          setCopied(true);
          setFailed(false);
          setTimeout(() => setCopied(false), 1800);
        }, () => setFailed(true));
      }}>
        {copied ? <Check size={14} /> : <Copy size={14} />}
        {copied ? "Copied" : "Copy"}
      </button>
      {failed && <span className="field-hint" role="alert">Can't copy the address. Select it and copy it.</span>}
    </div>
  );
}

/** The address other apps use to reach Kadan's AI models, and the developer reference. */
export default function ConnectOtherApps() {
  const address = useServerAddress();
  return (
    <section className="advanced-group" aria-labelledby="advanced-connect-apps">
      <h4 id="advanced-connect-apps">Connect other apps</h4>
      <p className="field-hint settings-row-note">
        If an app works with OpenAI, enter this address to use Kadan's AI models. Leave the API key blank.
      </p>
      {address && <CopyAddress value={`${address}/hikari/v1`} />}
      <a className="button advanced-link" href="/hikari/docs" target="_blank" rel="noreferrer">
        <ExternalLink size={14} />
        Read the developer reference
      </a>
    </section>
  );
}
