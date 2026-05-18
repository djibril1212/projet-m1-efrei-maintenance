"use client";

import * as React from "react";
import { motion } from "framer-motion";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Activity,
  AlertTriangle,
  Database,
  Gauge,
  Layers,
  TrendingUp,
} from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { api, type HealthResponse, type ModelInfoResponse } from "@/lib/api";

const failureByMachineType = [
  { type: "CNC", rate: 18.4 },
  { type: "Pump", rate: 12.7 },
  { type: "Compressor", rate: 16.1 },
  { type: "Robotic Arm", rate: 11.2 },
];

const failureByMode = [
  { mode: "idle", rate: 6.3 },
  { mode: "normal", rate: 14.2 },
  { mode: "peak", rate: 24.1 },
];

const failureTypes = [
  { name: "bearing", value: 1117, color: "#ef4444" },
  { name: "motor_overheat", value: 1060, color: "#f97316" },
  { name: "hydraulic", value: 728, color: "#eab308" },
  { name: "electrical", value: 655, color: "#3b82f6" },
];

const KPI_CARDS = [
  { icon: Database, label: "Enregistrements", value: "24 042", hint: "20 machines × 3 mois" },
  { icon: Layers, label: "Variables capteurs", value: "9", hint: "7 numériques + 2 catégorielles" },
  { icon: AlertTriangle, label: "Taux pannes 24h", value: "14.8 %", hint: "Déséquilibre 5.75:1" },
  { icon: TrendingUp, label: "ROC-AUC test", value: "0.991", hint: "Gradient Boosting" },
];

export default function DashboardPage() {
  const [health, setHealth] = React.useState<HealthResponse | null>(null);
  const [info, setInfo] = React.useState<ModelInfoResponse | null>(null);
  const [apiUp, setApiUp] = React.useState<boolean | null>(null);

  React.useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const [h, i] = await Promise.all([api.health(), api.modelInfo()]);
        if (!alive) return;
        setHealth(h);
        setInfo(i);
        setApiUp(true);
      } catch {
        if (alive) setApiUp(false);
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  return (
    <div className="container mx-auto max-w-6xl px-4 py-10">
      <motion.div
        initial={{ y: 10, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.4 }}
        className="mb-8 flex flex-wrap items-end justify-between gap-3"
      >
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Dashboard flotte</h1>
          <p className="text-muted-foreground">
            Vue d'ensemble des KPI maintenance & santé du service de prédiction.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {apiUp === null ? (
            <Badge variant="secondary">Connexion…</Badge>
          ) : apiUp ? (
            <Badge variant="success">
              <Activity className="mr-1 h-3 w-3" /> API live · {health?.model_name}
            </Badge>
          ) : (
            <Badge variant="destructive">API hors-ligne</Badge>
          )}
        </div>
      </motion.div>

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        {KPI_CARDS.map(({ icon: Icon, label, value, hint }, i) => (
          <motion.div
            key={label}
            initial={{ y: 20, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            transition={{ duration: 0.3, delay: i * 0.05 }}
          >
            <Card>
              <CardContent className="p-5">
                <div className="flex items-center justify-between">
                  <span className="text-xs uppercase tracking-wide text-muted-foreground">
                    {label}
                  </span>
                  <Icon className="h-4 w-4 text-muted-foreground" />
                </div>
                <div className="mt-2 text-2xl font-bold">{value}</div>
                <div className="mt-1 text-xs text-muted-foreground">{hint}</div>
              </CardContent>
            </Card>
          </motion.div>
        ))}
      </div>

      <div className="mt-6 grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Taux de panne par type de machine</CardTitle>
            <CardDescription>Pourcentage de pannes dans les 24h observées</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={failureByMachineType}>
                  <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                  <XAxis dataKey="type" fontSize={12} />
                  <YAxis fontSize={12} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--popover)",
                      border: "1px solid var(--border)",
                      borderRadius: 8,
                    }}
                  />
                  <Bar dataKey="rate" fill="oklch(0.488 0.243 264.376)" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Taux de panne par mode opératoire</CardTitle>
            <CardDescription>Mode "peak" = stress maximal</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={failureByMode}>
                  <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                  <XAxis dataKey="mode" fontSize={12} />
                  <YAxis fontSize={12} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--popover)",
                      border: "1px solid var(--border)",
                      borderRadius: 8,
                    }}
                  />
                  <Bar dataKey="rate" fill="oklch(0.696 0.17 162.48)" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      </div>

      <div className="mt-6 grid gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Répartition des types de défaillance</CardTitle>
            <CardDescription>Sur les 3 560 pannes observées</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={failureTypes}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    outerRadius={90}
                    innerRadius={55}
                    paddingAngle={2}
                  >
                    {failureTypes.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--popover)",
                      border: "1px solid var(--border)",
                      borderRadius: 8,
                    }}
                  />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Modèle déployé</CardTitle>
            <CardDescription>Métadonnées du service</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-sm">
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Nom</span>
              <span className="font-mono font-medium">{info?.model_name ?? "—"}</span>
            </div>
            <Separator />
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Tâche</span>
              <span className="font-medium">{info?.task ?? "—"}</span>
            </div>
            <Separator />
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Variable cible</span>
              <span className="font-mono">{info?.target ?? "—"}</span>
            </div>
            <Separator />
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">F1-score</span>
              <span className="font-semibold">
                {info?.best_metrics?.f1?.toFixed(3) ?? "—"}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">ROC-AUC</span>
              <span className="font-semibold">
                {info?.best_metrics?.roc_auc?.toFixed(3) ?? "—"}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Recall</span>
              <span className="font-semibold">
                {info?.best_metrics?.recall?.toFixed(3) ?? "—"}
              </span>
            </div>
            <Separator />
            <div className="flex items-start gap-2 rounded-md bg-muted p-3 text-xs">
              <Gauge className="mt-0.5 h-3.5 w-3.5 shrink-0 text-muted-foreground" />
              <span className="text-muted-foreground">
                Lancez l'API avec <code className="font-mono">uvicorn api.main:app --reload</code>{" "}
                pour voir les métadonnées en direct.
              </span>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
