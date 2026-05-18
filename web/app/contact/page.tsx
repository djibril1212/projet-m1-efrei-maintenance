"use client";

import * as React from "react";
import dynamic from "next/dynamic";
import { motion } from "framer-motion";
import { toast } from "sonner";
import { Mail, MapPin, Phone, Send } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";

const LeafletMap = dynamic(() => import("@/components/leaflet-map"), {
  ssr: false,
  loading: () => (
    <div className="flex h-full min-h-[360px] items-center justify-center rounded-md bg-muted text-sm text-muted-foreground">
      Chargement de la carte…
    </div>
  ),
});

const FACTORIES = [
  {
    name: "Usine Paris — Saint-Denis",
    position: [48.9356, 2.3539] as [number, number],
    description: "Site CNC + Robotic Arm. 6 machines instrumentées.",
  },
  {
    name: "Usine Lyon — Vaise",
    position: [45.7793, 4.8043] as [number, number],
    description: "Site Compressor. 4 machines instrumentées.",
  },
  {
    name: "Usine Toulouse — Blagnac",
    position: [43.6356, 1.3744] as [number, number],
    description: "Site Pump + Robotic Arm. 5 machines instrumentées.",
  },
  {
    name: "Usine Lille — Roubaix",
    position: [50.6927, 3.1759] as [number, number],
    description: "Site CNC. 5 machines instrumentées.",
  },
];

export default function ContactPage() {
  const [active, setActive] = React.useState<number>(0);
  const [submitting, setSubmitting] = React.useState(false);

  const onSubmit = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setSubmitting(true);
    setTimeout(() => {
      setSubmitting(false);
      toast.success("Message envoyé", {
        description: "Nous revenons vers vous sous 24h ouvrées.",
      });
      (e.target as HTMLFormElement).reset();
    }, 700);
  };

  return (
    <div className="container mx-auto max-w-6xl px-4 py-10">
      <motion.div
        initial={{ y: 10, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.4 }}
        className="mb-8"
      >
        <h1 className="text-3xl font-bold tracking-tight">Contact & sites instrumentés</h1>
        <p className="text-muted-foreground">
          Sélectionnez un site sur la liste pour zoomer sur la carte, ou écrivez-nous directement.
        </p>
      </motion.div>

      <div className="grid gap-6 lg:grid-cols-[400px_1fr]">
        <div className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">Sites de la flotte</CardTitle>
              <CardDescription>{FACTORIES.length} usines connectées</CardDescription>
            </CardHeader>
            <CardContent className="space-y-2">
              {FACTORIES.map((f, i) => (
                <button
                  key={f.name}
                  onClick={() => setActive(i)}
                  className={`w-full rounded-md border p-3 text-left text-sm transition-all hover:bg-accent ${
                    active === i ? "border-primary bg-primary/5" : ""
                  }`}
                >
                  <div className="flex items-start gap-2">
                    <MapPin className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
                    <div>
                      <div className="font-medium">{f.name}</div>
                      <div className="text-xs text-muted-foreground">{f.description}</div>
                    </div>
                  </div>
                </button>
              ))}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">Coordonnées</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3 text-sm">
              <div className="flex items-center gap-2">
                <Mail className="h-4 w-4 text-muted-foreground" />
                <a className="hover:underline" href="mailto:djibril.abaltou@icloud.com">
                  djibril.abaltou@icloud.com
                </a>
              </div>
              <div className="flex items-center gap-2">
                <Phone className="h-4 w-4 text-muted-foreground" />
                <span>+33 (0)1 23 45 67 89</span>
              </div>
              <div className="flex flex-wrap gap-2 pt-1">
                <Badge variant="outline">EFREI</Badge>
                <Badge variant="outline">M1 Dev. Manager Full Stack</Badge>
                <Badge variant="outline">2025-26</Badge>
              </div>
            </CardContent>
          </Card>
        </div>

        <div className="space-y-4">
          <Card className="overflow-hidden">
            <div className="h-[420px] w-full">
              <LeafletMap factories={FACTORIES} active={active} />
            </div>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Nous écrire</CardTitle>
              <CardDescription>
                Une question sur l'intégration de PredictiveMaint à votre SI ?
              </CardDescription>
            </CardHeader>
            <CardContent>
              <form onSubmit={onSubmit} className="grid gap-4 sm:grid-cols-2">
                <div className="space-y-2">
                  <Label htmlFor="name">Nom complet</Label>
                  <Input id="name" name="name" placeholder="Marie Dupont" required />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="email">Email</Label>
                  <Input id="email" type="email" name="email" placeholder="marie@usine.fr" required />
                </div>
                <div className="space-y-2 sm:col-span-2">
                  <Label htmlFor="subject">Sujet</Label>
                  <Input id="subject" name="subject" placeholder="Démo dashboard / intégration API" required />
                </div>
                <div className="space-y-2 sm:col-span-2">
                  <Label htmlFor="message">Message</Label>
                  <Textarea
                    id="message"
                    name="message"
                    placeholder="Décrivez votre besoin…"
                    rows={5}
                    required
                  />
                </div>
                <div className="sm:col-span-2">
                  <Button type="submit" disabled={submitting} className="w-full sm:w-auto">
                    <Send className="mr-2 h-4 w-4" />
                    {submitting ? "Envoi…" : "Envoyer le message"}
                  </Button>
                </div>
              </form>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
