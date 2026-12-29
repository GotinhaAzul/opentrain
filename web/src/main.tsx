import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./styles.css";
import "./revamp.css";
import "./sidebar.css";
import "./surfaces.css";
import "./conversation.css";
import "./platform.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
