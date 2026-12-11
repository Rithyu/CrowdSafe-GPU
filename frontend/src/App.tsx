import { NavLink, Route, Routes } from "react-router-dom";
import { OperationsOverview } from "./pages/OperationsOverview";
import { LiveSimulation } from "./pages/LiveSimulation";
import { VideoScenario } from "./pages/VideoScenario";

const navItems = [
  { to: "/", label: "Operations Overview" },
  { to: "/simulation", label: "Live Crowd Simulation" },
  { to: "/video", label: "Video Evacuation Scenario" },
];

export default function App() {
  return (
    <div className="flex h-full min-h-screen">
      <nav className="w-56 shrink-0 border-r border-slate-800 bg-slate-950 p-4">
        <div className="mb-6 text-sm font-semibold tracking-wide text-slate-100">
          CrowdSafe<span className="text-sky-500">-GPU</span>
        </div>
        <ul className="space-y-1">
          {navItems.map((item) => (
            <li key={item.to}>
              <NavLink
                to={item.to}
                end
                className={({ isActive }) =>
                  `block rounded px-3 py-2 text-sm ${
                    isActive ? "bg-sky-900/50 text-sky-300" : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
                  }`
                }
              >
                {item.label}
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>
      <main className="flex-1 bg-slate-950">
        <Routes>
          <Route path="/" element={<OperationsOverview />} />
          <Route path="/simulation" element={<LiveSimulation />} />
          <Route path="/video" element={<VideoScenario />} />
        </Routes>
      </main>
    </div>
  );
}
