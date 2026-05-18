"use client";

import * as React from "react";
import { MapContainer, TileLayer, Marker, Popup, useMap } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

// Fix marker icon paths (default Webpack/Vite bundling issue)
delete (L.Icon.Default.prototype as unknown as { _getIconUrl?: unknown })._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png",
  iconUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png",
  shadowUrl: "https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png",
});

export interface FactoryPin {
  name: string;
  position: [number, number];
  description?: string;
}

function FlyTo({ position }: { position: [number, number] }) {
  const map = useMap();
  React.useEffect(() => {
    map.flyTo(position, 12, { duration: 1.2 });
  }, [map, position]);
  return null;
}

interface LeafletMapProps {
  factories: FactoryPin[];
  active?: number;
}

export default function LeafletMap({ factories, active }: LeafletMapProps) {
  const center: [number, number] = factories[0]?.position ?? [48.8566, 2.3522];

  return (
    <MapContainer
      center={center}
      zoom={6}
      scrollWheelZoom
      style={{ height: "100%", width: "100%", minHeight: 360 }}
    >
      <TileLayer
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
      />
      {factories.map((f, i) => (
        <Marker key={f.name} position={f.position}>
          <Popup>
            <strong>{f.name}</strong>
            {f.description && (
              <>
                <br />
                <span>{f.description}</span>
              </>
            )}
          </Popup>
        </Marker>
      ))}
      {typeof active === "number" && factories[active] && (
        <FlyTo position={factories[active].position} />
      )}
    </MapContainer>
  );
}
