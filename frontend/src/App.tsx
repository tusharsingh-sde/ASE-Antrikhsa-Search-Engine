import { useCallback, useEffect, useState } from "react";
import { fetchHealth, fetchStats } from "./lib/api";
import type { HealthResponse, StatsResponse } from "./types/api";
import { InfoDrawer, type DrawerTab } from "./components/InfoDrawer";
import { LandingScreen } from "./components/LandingScreen";
import { WorkspaceScreen } from "./components/WorkspaceScreen";

type RouteState =
  | { view: "landing" }
  | { view: "workspace"; mode: "image" | "text" };

function parseRouteFromLocation(): RouteState {
  if (typeof window === "undefined") return { view: "landing" };
  const path = window.location.pathname;
  if (path.startsWith("/workspace")) {
    const modeParam = new URLSearchParams(window.location.search).get("mode");
    return { view: "workspace", mode: modeParam === "text" ? "text" : "image" };
  }
  return { view: "landing" };
}

export default function App() {
  const [route, setRoute] = useState<RouteState>(parseRouteFromLocation);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stats, setStats] = useState<StatsResponse | null>(null);

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<DrawerTab>("architecture");

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth(null));
    fetchStats().then(setStats).catch(() => setStats(null));
  }, []);

  useEffect(() => {
    const onPopState = () => setRoute(parseRouteFromLocation());
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const navigateLanding = useCallback(() => {
    window.history.pushState({}, "", "/");
    setRoute({ view: "landing" });
  }, []);

  const navigateWorkspace = useCallback((mode: "image" | "text") => {
    window.history.pushState({}, "", `/workspace?mode=${mode}`);
    setRoute({ view: "workspace", mode });
    window.scrollTo({ top: 0 });
  }, []);

  const openDrawer = useCallback((tab: DrawerTab) => {
    setDrawerTab(tab);
    setDrawerOpen(true);
  }, []);

  return (
    <>
      {route.view === "landing" ? (
        <LandingScreen
          onSelectMode={navigateWorkspace}
          onOpenDrawer={openDrawer}
          health={health}
          stats={stats}
        />
      ) : (
        <WorkspaceScreen
          mode={route.mode}
          onModeChange={navigateWorkspace}
          onBackHome={navigateLanding}
          onOpenDrawer={openDrawer}
          stats={stats}
        />
      )}

      <InfoDrawer
        open={drawerOpen}
        tab={drawerTab}
        onTabChange={setDrawerTab}
        onClose={() => setDrawerOpen(false)}
        health={health}
        stats={stats}
      />
    </>
  );
}
