"use client";

import * as React from "react";
import { motion } from "framer-motion";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Cell,
} from "recharts";
import { Brain, Lightbulb, Sparkles, Target } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { api, type ExplainResponse, type ModelInfoResponse } from "@/lib/api";

const SHAP_FALLBACK: ExplainResponse = {
  method: "SHAP TreeExplainer (sample of 500 test rows)",
  top_features: [
    { feature: "rpm", mean_abs_shap: 0.062 },
    { feature: "temperature_motor", mean_abs_shap: 0.058 },
    { feature: "vibration_rms", mean_abs_shap: 0.051 },
    { feature: "hours_since_maintenance", mean_abs_shap: 0.044 },
    { feature: "pressure_level", mean_abs_shap: 0.038 },
  ],
};

const INSIGHTS: Record<string, string> = {
  rpm: "Variations atypiques de vitesse = signal précoce d'instabilité mécanique ou d'usure de transmission.",
  temperature_motor: "Élévation soutenue de la T° moteur précède quasi-systématiquement les pannes thermiques.",
  vibration_rms: "L'augmentation des vibrations RMS révèle balourd, usure roulement ou désalignement.",
  hours_since_maintenance: "Usure cumulative : passé 500h, le risque augmente significativement.",
  pressure_level: "Une pression anormale signale typiquement une fuite hydraulique imminente.",
  current_phase_avg: "Surconsommation électrique = signe précoce de défaillance bobinage ou roulement.",
  ambient_temp: "La T° ambiante module les autres signaux (effet exogène à isoler).",
};

const colors = ["#dc2626", "#ea580c", "#ca8a04", "#16a34a", "#0891b2", "#7c3aed", "#db2777"];

export default function ExplainPage() {
  const [explain, setExplain] = React.useState<ExplainResponse | null>(null);
  const [info, setInfo] = React.useState<ModelInfoResponse | null>(null);
  const [usingFallback, setUsingFallback] = React.useState(false);

  React.useEffect(() => {
    (async () => {
      try {
        const [e, i] = await Promise.all([api.explain(), api.modelInfo()]);
        setExplain(e);
        setInfo(i);
      } catch {
        setExplain(SHAP_FALLBACK);
        setUsingFallback(true);
      }
    })();
  }, []);

  const features = explain?.top_features ?? SHAP_FALLBACK.top_features;
  const chartData = [...features].slice(0, 10).reverse().map((f, i) => ({
    feature: f.feature,
    impact: Number(f.mean_abs_shap.toFixed(4)),
    color: colors[i % colors.length],
  }));

  return (
    <div className="container mx-auto max-w-6xl px-4 py-10">
      <motion.div
        initial={{ y: 10, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.4 }}
        className="mb-8"
      >
        <div className="flex items-center gap-2">
          <h1 className="text-3xl font-bold tracking-tight">Interprétabilité SHAP</h1>
          {usingFallback && <Badge variant="outline">données mock</Badge>}
        </div>
        <p className="text-muted-foreground">
          Pourquoi le modèle prédit ce qu'il prédit — méthode SHAP TreeExplainer.
        </p>
      </motion.div>

      <div className="grid gap-4 md:grid-cols-3">
        <motion.div
          initial={{ y: 20, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ duration: 0.3 }}
        >
          <Card>
            <CardContent className="p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs uppercase tracking-wide text-muted-foreground">
                  Méthode
                </span>
                <Brain className="h-4 w-4 text-muted-foreground" />
              </div>
              <div className="mt-2 text-base font-semibold">SHAP TreeExplainer</div>
              <div className="mt-1 text-xs text-muted-foreground">
                Échantillon de 500 prédictions test
              </div>
            </CardContent>
          </Card>
        </motion.div>
        <motion.div
          initial={{ y: 20, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ duration: 0.3, delay: 0.05 }}
        >
          <Card>
            <CardContent className="p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs uppercase tracking-wide text-muted-foreground">
                  Seuil optimisé
                </span>
                <Target className="h-4 w-4 text-muted-foreground" />
              </div>
              <div className="mt-2 text-2xl font-bold">
                {info?.optimal_threshold?.toFixed(3) ?? "0.832"}
              </div>
              <div className="mt-1 text-xs text-muted-foreground">
                F1 @ seuil = {info?.metrics_at_optimal_threshold?.f1?.toFixed(3) ?? "0.917"}
              </div>
            </CardContent>
          </Card>
        </motion.div>
        <motion.div
          initial={{ y: 20, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ duration: 0.3, delay: 0.1 }}
        >
          <Card>
            <CardContent className="p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs uppercase tracking-wide text-muted-foreground">
                  Tuning
                </span>
                <Sparkles className="h-4 w-4 text-muted-foreground" />
              </div>
              <div className="mt-2 text-2xl font-bold">
                {info?.tuning?.best_cv_f1?.toFixed(3) ?? "0.903"}
              </div>
              <div className="mt-1 text-xs text-muted-foreground">
                CV F1 après RandomizedSearch ({info?.tuning?.n_iter ?? 30} itérations)
              </div>
            </CardContent>
          </Card>
        </motion.div>
      </div>

      <div className="mt-6 grid gap-4 lg:grid-cols-[1fr_360px]">
        <Card>
          <CardHeader>
            <CardTitle>Top features SHAP — vision globale</CardTitle>
            <CardDescription>
              Plus la valeur |SHAP| moyenne est élevée, plus la variable influence la prédiction.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-96 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} layout="vertical" margin={{ left: 24, right: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" className="stroke-muted" horizontal={false} />
                  <XAxis type="number" fontSize={12} />
                  <YAxis dataKey="feature" type="category" fontSize={12} width={140} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--popover)",
                      border: "1px solid var(--border)",
                      borderRadius: 8,
                    }}
                  />
                  <Bar dataKey="impact" radius={[0, 6, 6, 0]}>
                    {chartData.map((entry, i) => (
                      <Cell key={i} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Lightbulb className="h-4 w-4 text-amber-500" />
              Insights métier
            </CardTitle>
            <CardDescription>
              Pour chaque feature top, ce qu'elle signifie côté maintenance.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-sm">
            {features.slice(0, 5).map((f, i) => {
              const key = f.feature.split("_")[0] === "machine"
                ? "machine_type"
                : f.feature in INSIGHTS
                ? f.feature
                : f.feature.split("_")[0];
              const insight = INSIGHTS[f.feature] ?? INSIGHTS[key] ?? "Contribue à la décision globale.";
              return (
                <div key={f.feature}>
                  <div className="flex items-center gap-2">
                    <div
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: colors[i] }}
                    />
                    <span className="font-mono text-xs font-semibold">{f.feature}</span>
                    <span className="ml-auto font-mono text-xs text-muted-foreground">
                      {f.mean_abs_shap.toFixed(4)}
                    </span>
                  </div>
                  <p className="ml-4 mt-1 text-xs text-muted-foreground">{insight}</p>
                  {i < features.slice(0, 5).length - 1 && <Separator className="mt-3" />}
                </div>
              );
            })}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
