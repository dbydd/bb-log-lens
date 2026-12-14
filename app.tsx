import { definePluginApp } from "@get-bb/plugin-sdk/app";
import { LogLensPanel } from "@/components/log-lens/LogLensPanel";
import "./app.css";

export default definePluginApp((app) => {
  // One action tab per thread: open it from the thread's Actions menu and
  // Log Lens reads that thread environment's logs without spending tokens.
  app.slots.experimental_tab({
    context: { kind: "thread" },
    availability: "action",
    id: "dashboard",
    title: "Log Lens",
    tooltip: "Inspect training logs and experiment metrics",
    icon: "Activity",
    component: LogLensPanel,
    run: ({ panel }) => {
      panel.openTab({
        tab: {
          id: "dashboard",
          context: { kind: "thread" },
          availability: "action",
        },
      });
    },
  });
});
