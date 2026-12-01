import { client } from "../hikari/api/generated/client.gen";
import App from "./App";
import OwnerAuthGate from "./OwnerAuthGate";
import "./styles.css";

// Hikari's API is served under /hikari; generated paths start at /v1.
client.setConfig({ baseUrl: "/hikari" });

export default function KadanRoot() {
  return (
    <OwnerAuthGate>
      <App />
    </OwnerAuthGate>
  );
}
