"use client";

import * as React from "react";
import { motion } from "framer-motion";
import { toast } from "sonner";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  RotateCcw,
  ShieldAlert,
  Thermometer,
  Wand2,
  Wrench,
} from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Badge } from "@/components/ui/badge";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { RiskGauge } from "@/components/risk-gauge";
import {
  api,
  type MachineType,
  type OperatingMode,
  type PredictionResponse,
  type SensorReading,
} from "@/lib/api";

interface SliderField {
  key: keyof Pick<
    SensorReading,
    | "vibration_rms"
    | "temperature_motor"
    | "current_phase_avg"
    | "pressure_level"
    | "rpm"
    | "hours_since_maintenance"
    | "ambient_temp"
  >;
  label: string;
  min: number;
  max: number;
  step: number;
  unit: string;
}

const SLIDER_FIELDS: SliderField[] = [
  { key: "vibration_rms", label: "Vibrations RMS", min: 0, max: 10, step: 0.1, unit: "g" },
  { key: "temperature_motor", label: "Température moteur", min: 0, max: 150, step: 1, unit: "°C" },
  { key: "current_phase_avg", label: "Courant phase moyen", min: 0, max: 30, step: 0.1, unit: "A" },
  { key: "pressure_level", label: "Pression", min: 0, max: 100, step: 1, unit: "bar" },
  { key: "rpm", label: "RPM", min: 0, max: 5000, step: 50, unit: "rpm" },
  {
    key: "hours_since_maintenance",
    label: "Heures depuis maintenance",
    min: 0,
    max: 1000,
    step: 10,
    unit: "h",
  },
  { key: "ambient_temp", label: "Température ambiante", min: -10, max: 50, step: 0.5, unit: "°C" },
];

const PRESETS: Record<string, SensorReading> = {
  Nominal: {
    vibration_rms: 1.2,
    temperature_motor: 55,
    current_phase_avg: 7,
    pressure_level: 28,
    rpm: 1500,
    hours_since_maintenance: 120,
    ambient_temp: 22,
    machine_type: "CNC",
    operating_mode: "normal",
  },
  "Stress thermique": {
    vibration_rms: 2.8,
    temperature_motor: 95,
    current_phase_avg: 14,
    pressure_level: 55,
    rpm: 2800,
    hours_since_maintenance: 450,
    ambient_temp: 28,
    machine_type: "Compressor",
    operating_mode: "peak",
  },
  Critique: {
    vibration_rms: 7.2,
    temperature_motor: 118,
    current_phase_avg: 22,
    pressure_level: 78,
    rpm: 4200,
    hours_since_maintenance: 820,
    ambient_temp: 32,
    machine_type: "CNC",
    operating_mode: "peak",
  },
};

const riskStyles: Record<string, { variant: "success" | "warning" | "critical" | "secondary"; label: string; icon: typeof Activity }> = {
  LOW: { variant: "success", label: "Fonctionnement nominal", icon: CheckCircle2 },
  MODERATE: { variant: "warning", label: "Surveillance accrue", icon: Activity },
  ELEVATED: { variant: "warning", label: "Intervention sous 24h", icon: AlertTriangle },
  CRITICAL: { variant: "critical", label: "Arrêt préventif immédiat", icon: ShieldAlert },
};

export default function PredictPage() {
  const [reading, setReading] = React.useState<SensorReading>(PRESETS.Nominal);
  const [loading, setLoading] = React.useState(false);
  const [result, setResult] = React.useState<PredictionResponse | null>(null);

  const update = <K extends keyof SensorReading>(key: K, value: SensorReading[K]) =>
    setReading((r) => ({ ...r, [key]: value }));

  const submit = React.useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.predict(reading);
      setResult(res);
      toast.success(`Prédiction · ${res.risk_level}`, {
        description: `Probabilité de panne ${(res.failure_probability * 100).toFixed(1)} %`,
      });
    } catch (e) {
      const msg = e instanceof Error ? e.message : "Erreur inconnue";
      toast.error("API injoignable", {
        description: `${msg} — vérifiez que FastAPI tourne sur :8000`,
      });
    } finally {
      setLoading(false);
    }
  }, [reading]);

  const risk = result ? riskStyles[result.risk_level] : null;

  return (
    <div className="container mx-auto max-w-6xl px-4 py-10">
      <motion.div
        initial={{ y: 10, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.4 }}
        className="mb-8"
      >
        <h1 className="text-3xl font-bold tracking-tight">Simulateur de prédiction</h1>
        <p className="text-muted-foreground">
          Saisissez les mesures capteurs et obtenez la probabilité de panne dans les 24h.
        </p>
      </motion.div>

      <div className="grid gap-6 lg:grid-cols-[1fr_360px]">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center justify-between">
              <span className="flex items-center gap-2">
                <Wrench className="h-4 w-4" /> Capteurs & contexte machine
              </span>
              <div className="flex gap-1">
                {Object.keys(PRESETS).map((name) => (
                  <Button
                    key={name}
                    size="sm"
                    variant="outline"
                    onClick={() => setReading(PRESETS[name])}
                  >
                    {name}
                  </Button>
                ))}
              </div>
            </CardTitle>
            <CardDescription>
              Les bornes des sliders correspondent aux plages observées dans le dataset industriel.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-6">
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-2">
                <Label>Type de machine</Label>
                <Select
                  value={reading.machine_type}
                  onValueChange={(v) => update("machine_type", v as MachineType)}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="CNC">CNC</SelectItem>
                    <SelectItem value="Pump">Pump</SelectItem>
                    <SelectItem value="Compressor">Compressor</SelectItem>
                    <SelectItem value="Robotic Arm">Robotic Arm</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-2">
                <Label>Mode opératoire</Label>
                <Select
                  value={reading.operating_mode}
                  onValueChange={(v) => update("operating_mode", v as OperatingMode)}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="idle">idle</SelectItem>
                    <SelectItem value="normal">normal</SelectItem>
                    <SelectItem value="peak">peak</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>

            <Separator />

            <div className="grid gap-5 sm:grid-cols-2">
              {SLIDER_FIELDS.map((f) => (
                <div key={f.key} className="space-y-2">
                  <div className="flex items-center justify-between text-sm">
                    <Label className="flex items-center gap-1.5 text-sm">
                      {f.key === "temperature_motor" && <Thermometer className="h-3.5 w-3.5" />}
                      {f.label}
                    </Label>
                    <span className="font-mono text-xs text-muted-foreground">
                      {reading[f.key].toFixed(f.step < 1 ? 1 : 0)} {f.unit}
                    </span>
                  </div>
                  <Slider
                    min={f.min}
                    max={f.max}
                    step={f.step}
                    value={[reading[f.key]]}
                    onValueChange={([v]) => update(f.key, v)}
                  />
                </div>
              ))}
            </div>

            <Separator />

            <div className="flex flex-col gap-2 sm:flex-row">
              <Button onClick={submit} disabled={loading} className="flex-1">
                {loading ? (
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                ) : (
                  <Wand2 className="mr-2 h-4 w-4" />
                )}
                {loading ? "Inférence en cours…" : "Prédire le risque de panne"}
              </Button>
              <Button variant="outline" onClick={() => setReading(PRESETS.Nominal)}>
                <RotateCcw className="mr-2 h-4 w-4" />
                Reset
              </Button>
            </div>
          </CardContent>
        </Card>

        <div className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>Résultat</CardTitle>
              <CardDescription>
                {result
                  ? `Modèle : ${result.model_name} · seuil ${result.threshold}`
                  : "En attente d'une prédiction…"}
              </CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col items-center gap-4">
              <RiskGauge probability={result?.failure_probability ?? 0} />
              <div className="flex flex-col items-center gap-2">
                {risk && (
                  <Badge variant={risk.variant}>
                    <risk.icon className="mr-1 h-3 w-3" />
                    {result?.risk_level}
                  </Badge>
                )}
                <p className="text-center text-sm text-muted-foreground">
                  {risk?.label ?? "Renseignez les capteurs et lancez la prédiction."}
                </p>
              </div>
            </CardContent>
          </Card>

          {result && (
            <motion.div
              initial={{ y: 10, opacity: 0 }}
              animate={{ y: 0, opacity: 1 }}
              transition={{ duration: 0.3 }}
            >
              <Card>
                <CardHeader>
                  <CardTitle className="text-base">Décision recommandée</CardTitle>
                </CardHeader>
                <CardContent className="space-y-2 text-sm">
                  {result.risk_level === "CRITICAL" && (
                    <p>
                      ⛔ Arrêt préventif immédiat. Inspection vibration + thermique. Mobiliser une
                      équipe technique.
                    </p>
                  )}
                  {result.risk_level === "ELEVATED" && (
                    <p>
                      ⚠️ Planifier une intervention dans les 24h. Vérifier en priorité vibrations
                      &amp; température moteur.
                    </p>
                  )}
                  {result.risk_level === "MODERATE" && (
                    <p>
                      🟡 Surveillance renforcée. Contrôle complémentaire dans 8h, suivi des dérives
                      capteurs.
                    </p>
                  )}
                  {result.risk_level === "LOW" && (
                    <p>
                      🟢 Fonctionnement nominal. Maintenir le cycle préventif standard.
                    </p>
                  )}
                </CardContent>
              </Card>
            </motion.div>
          )}
        </div>
      </div>
    </div>
  );
}
