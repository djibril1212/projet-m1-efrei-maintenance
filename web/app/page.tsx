"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Brain,
  Cpu,
  Gauge,
  ShieldCheck,
  Zap,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

const features = [
  {
    icon: Brain,
    title: "4 modèles ML/DL comparés",
    body: "Logistic Regression, Random Forest, Gradient Boosting et MLP — sélection scientifique du meilleur compromis.",
  },
  {
    icon: ShieldCheck,
    title: "Anti-fuite & validation croisée",
    body: "Pipeline scikit-learn complet, SMOTE intra-fold, validation stratifiée 5-folds — résultats robustes et reproductibles.",
  },
  {
    icon: Activity,
    title: "API REST + Dashboard",
    body: "FastAPI documenté (Swagger) + interface décisionnelle Next.js — du laboratoire à la production.",
  },
  {
    icon: AlertTriangle,
    title: "Alertes risque temps réel",
    body: "Niveaux LOW → CRITICAL et recommandations actionnables pour le responsable maintenance.",
  },
  {
    icon: BarChart3,
    title: "Interprétabilité",
    body: "Permutation importance — chaque prédiction est défendable, chaque variable a un poids quantifié.",
  },
  {
    icon: Cpu,
    title: "Industrialisation",
    body: "Pipeline sérialisé (joblib), CLI, conteneurisable — prêt à brancher sur un ERP ou un SCADA.",
  },
];

const stats = [
  { value: "0.864", label: "F1-score" },
  { value: "0.991", label: "ROC-AUC" },
  { value: "94.8 %", label: "Recall pannes" },
  { value: "24 042", label: "Échantillons" },
];

export default function HomePage() {
  return (
    <div className="relative">
      <div className="absolute inset-0 -z-10 bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-primary/10 via-background to-background" />

      <section className="container mx-auto max-w-6xl px-4 pb-16 pt-16 sm:pt-24">
        <motion.div
          initial={{ y: 20, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ duration: 0.5 }}
          className="mx-auto max-w-3xl text-center"
        >
          <Badge variant="secondary" className="mb-6">
            <Zap className="mr-1 h-3 w-3" /> Projet M1 Data Science — EFREI 2025-26
          </Badge>
          <h1 className="text-balance text-4xl font-bold tracking-tight sm:text-5xl md:text-6xl">
            Anticipez les pannes industrielles{" "}
            <span className="bg-gradient-to-r from-primary via-fuchsia-500 to-orange-500 bg-clip-text text-transparent">
              avant qu'elles arrivent
            </span>
          </h1>
          <p className="mt-6 text-balance text-lg text-muted-foreground">
            PredictiveMaint transforme vos signaux capteurs (vibration, température, RPM, pression) en
            une probabilité de panne dans les 24 heures, avec un niveau de risque actionnable et une
            explication métier.
          </p>
          <div className="mt-8 flex flex-col items-center justify-center gap-3 sm:flex-row">
            <Button size="lg" asChild>
              <Link href="/predict">
                <Gauge className="mr-2 h-4 w-4" /> Tester une prédiction
              </Link>
            </Button>
            <Button size="lg" variant="outline" asChild>
              <Link href="/dashboard">
                Voir le dashboard <ArrowRight className="ml-2 h-4 w-4" />
              </Link>
            </Button>
          </div>
        </motion.div>

        <motion.div
          initial={{ y: 30, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ duration: 0.6, delay: 0.2 }}
          className="mt-16 grid grid-cols-2 gap-4 sm:grid-cols-4"
        >
          {stats.map(({ value, label }) => (
            <Card key={label} className="text-center">
              <CardContent className="p-6">
                <div className="text-2xl font-bold sm:text-3xl">{value}</div>
                <div className="mt-1 text-xs text-muted-foreground sm:text-sm">{label}</div>
              </CardContent>
            </Card>
          ))}
        </motion.div>
      </section>

      <section className="container mx-auto max-w-6xl px-4 pb-24">
        <motion.div
          initial={{ opacity: 0 }}
          whileInView={{ opacity: 1 }}
          viewport={{ once: true }}
          transition={{ duration: 0.5 }}
          className="mx-auto mb-12 max-w-2xl text-center"
        >
          <h2 className="text-3xl font-bold tracking-tight sm:text-4xl">
            Une chaîne ML complète, du capteur à la décision
          </h2>
          <p className="mt-3 text-muted-foreground">
            Tous les composants nécessaires à un MVP industriel — sans dette technique cachée.
          </p>
        </motion.div>

        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {features.map(({ icon: Icon, title, body }, i) => (
            <motion.div
              key={title}
              initial={{ y: 20, opacity: 0 }}
              whileInView={{ y: 0, opacity: 1 }}
              viewport={{ once: true }}
              transition={{ duration: 0.3, delay: i * 0.05 }}
            >
              <Card className="h-full transition-all hover:shadow-md hover:-translate-y-0.5">
                <CardContent className="p-6">
                  <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10 text-primary">
                    <Icon className="h-5 w-5" />
                  </div>
                  <h3 className="text-base font-semibold">{title}</h3>
                  <p className="mt-1.5 text-sm text-muted-foreground">{body}</p>
                </CardContent>
              </Card>
            </motion.div>
          ))}
        </div>
      </section>

      <section className="border-t bg-muted/30">
        <div className="container mx-auto max-w-6xl px-4 py-16 text-center">
          <h2 className="text-2xl font-bold sm:text-3xl">Prêt à tester votre première prédiction ?</h2>
          <p className="mt-2 text-muted-foreground">
            Renseignez les capteurs, obtenez le risque de panne en moins d'une seconde.
          </p>
          <Button size="lg" className="mt-6" asChild>
            <Link href="/predict">
              Lancer le simulateur <ArrowRight className="ml-2 h-4 w-4" />
            </Link>
          </Button>
        </div>
      </section>
    </div>
  );
}
