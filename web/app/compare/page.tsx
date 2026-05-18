"use client";

import * as React from "react";
import { motion } from "framer-motion";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Award, ScrollText, Sparkles } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

interface ModelRow {
  model: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  pr_auc: number;
  cv_f1_mean: number;
  cv_f1_std: number;
}

const RESULTS: ModelRow[] = [
  {
    model: "LogisticRegression",
    accuracy: 0.910,
    precision: 0.641,
    recall: 0.895,
    f1: 0.747,
    roc_auc: 0.959,
    pr_auc: 0.838,
    cv_f1_mean: 0.745,
    cv_f1_std: 0.011,
  },
  {
    model: "RandomForest",
    accuracy: 0.951,
    precision: 0.774,
    recall: 0.948,
    f1: 0.852,
    roc_auc: 0.991,
    pr_auc: 0.951,
    cv_f1_mean: 0.861,
    cv_f1_std: 0.006,
  },
  {
    model: "GradientBoosting",
    accuracy: 0.956,
    precision: 0.793,
    recall: 0.948,
    f1: 0.864,
    roc_auc: 0.991,
    pr_auc: 0.953,
    cv_f1_mean: 0.873,
    cv_f1_std: 0.014,
  },
  {
    model: "MLP (DL)",
    accuracy: 0.948,
    precision: 0.767,
    recall: 0.927,
    f1: 0.840,
    roc_auc: 0.983,
    pr_auc: 0.897,
    cv_f1_mean: 0.838,
    cv_f1_std: 0.009,
  },
];

const CHART_METRICS = ["precision", "recall", "f1", "roc_auc"] as const;
type ChartMetric = (typeof CHART_METRICS)[number];

const chartData = CHART_METRICS.map((m) => {
  const row: Record<string, string | number> = { metric: m.replace("_", "-").toUpperCase() };
  for (const r of RESULTS) row[r.model] = r[m];
  return row;
});

const colors = ["#60a5fa", "#34d399", "#f59e0b", "#a78bfa"];

const bestRow = RESULTS.reduce((a, b) => (b.f1 > a.f1 ? b : a));

export default function ComparePage() {
  return (
    <div className="container mx-auto max-w-6xl px-4 py-10">
      <motion.div
        initial={{ y: 10, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.4 }}
        className="mb-8"
      >
        <h1 className="text-3xl font-bold tracking-tight">Comparaison des modèles</h1>
        <p className="text-muted-foreground">
          4 modèles entraînés, évalués sur le même test set (4 809 échantillons) avec validation
          croisée stratifiée 5-folds.
        </p>
      </motion.div>

      <motion.div
        initial={{ scale: 0.98, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        transition={{ duration: 0.4 }}
      >
        <Card className="mb-6 border-primary/30 bg-primary/5">
          <CardContent className="flex flex-col items-start gap-3 p-5 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-full bg-primary/10 text-primary">
                <Award className="h-5 w-5" />
              </div>
              <div>
                <div className="text-sm text-muted-foreground">Modèle retenu</div>
                <div className="text-lg font-bold">{bestRow.model}</div>
              </div>
            </div>
            <div className="flex flex-wrap gap-2">
              <Badge variant="secondary">F1 = {bestRow.f1.toFixed(3)}</Badge>
              <Badge variant="secondary">ROC-AUC = {bestRow.roc_auc.toFixed(3)}</Badge>
              <Badge variant="secondary">Recall = {bestRow.recall.toFixed(3)}</Badge>
            </div>
          </CardContent>
        </Card>
      </motion.div>

      <Tabs defaultValue="table">
        <TabsList>
          <TabsTrigger value="table">
            <ScrollText className="mr-1.5 h-3.5 w-3.5" /> Tableau
          </TabsTrigger>
          <TabsTrigger value="chart">
            <Sparkles className="mr-1.5 h-3.5 w-3.5" /> Graphique
          </TabsTrigger>
        </TabsList>

        <TabsContent value="table" className="mt-4">
          <Card>
            <CardHeader>
              <CardTitle>Métriques comparatives</CardTitle>
              <CardDescription>
                Le F1-score est le critère de sélection (déséquilibre 5.75:1).
              </CardDescription>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Modèle</TableHead>
                    <TableHead className="text-right">Accuracy</TableHead>
                    <TableHead className="text-right">Precision</TableHead>
                    <TableHead className="text-right">Recall</TableHead>
                    <TableHead className="text-right">F1</TableHead>
                    <TableHead className="text-right">ROC-AUC</TableHead>
                    <TableHead className="text-right">PR-AUC</TableHead>
                    <TableHead className="text-right">CV F1 (5-fold)</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {RESULTS.map((r) => {
                    const isBest = r.model === bestRow.model;
                    return (
                      <TableRow key={r.model} className={isBest ? "bg-primary/5" : ""}>
                        <TableCell className="font-medium">
                          <div className="flex items-center gap-2">
                            {r.model}
                            {isBest && (
                              <Badge variant="success" className="text-[10px]">
                                BEST
                              </Badge>
                            )}
                          </div>
                        </TableCell>
                        <TableCell className="text-right font-mono">
                          {r.accuracy.toFixed(3)}
                        </TableCell>
                        <TableCell className="text-right font-mono">
                          {r.precision.toFixed(3)}
                        </TableCell>
                        <TableCell className="text-right font-mono">
                          {r.recall.toFixed(3)}
                        </TableCell>
                        <TableCell className="text-right font-mono font-semibold">
                          {r.f1.toFixed(3)}
                        </TableCell>
                        <TableCell className="text-right font-mono">
                          {r.roc_auc.toFixed(3)}
                        </TableCell>
                        <TableCell className="text-right font-mono">
                          {r.pr_auc.toFixed(3)}
                        </TableCell>
                        <TableCell className="text-right font-mono text-xs">
                          {r.cv_f1_mean.toFixed(3)} ± {r.cv_f1_std.toFixed(3)}
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </CardContent>
          </Card>

          <Card className="mt-4">
            <CardHeader>
              <CardTitle className="text-base">Justification du choix final</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-sm text-muted-foreground">
              <p>
                <strong className="text-foreground">Gradient Boosting</strong> domine sur toutes les
                métriques sensibles au déséquilibre (F1, PR-AUC) tout en gardant une stabilité CV
                comparable au Random Forest. Le MLP (Deep Learning) est <em>inférieur</em>, ce qui
                confirme que sur données tabulaires de cette taille, les ensembles d'arbres restent
                supérieurs.
              </p>
              <p>
                La Logistic Regression sert de baseline interprétable : son F1 de 0.747 illustre le
                gain réel apporté par les modèles non-linéaires (+0.12 F1 absolu).
              </p>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="chart" className="mt-4">
          <Card>
            <CardHeader>
              <CardTitle>Comparaison visuelle des métriques</CardTitle>
              <CardDescription>Métriques côte à côte pour les 4 modèles</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="h-96 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                    <XAxis dataKey="metric" fontSize={12} />
                    <YAxis domain={[0.5, 1]} fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--popover)",
                        border: "1px solid var(--border)",
                        borderRadius: 8,
                      }}
                    />
                    <Legend />
                    {RESULTS.map((r, i) => (
                      <Bar
                        key={r.model}
                        dataKey={r.model}
                        fill={colors[i]}
                        radius={[4, 4, 0, 0]}
                      />
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
}
