import React, { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { useRobots } from "@/hooks/useRobots";
import { useApi } from "@/contexts/ApiContext";
import CameraFeed from "./CameraFeed";

interface ServerCamera {
  deviceId: string;
  role: string | null;
  capture?: { width: number; height: number; rotation: 0 | 90 | 180 | 270 };
}

const TeleopCameraPanel: React.FC = () => {
  const [enabled, setEnabled] = useState(false);
  // Bumped by the retry button to remount the feeds (a fresh getUserMedia
  // attempt) — useful if a camera was unplugged and reconnected.
  const [reloadKey, setReloadKey] = useState(0);
  const { selectedRecord, isLoading: robotsLoading } = useRobots();

  // Feeds come solely from the robot's configured cameras; each carries a stored
  // browser device_id we stream directly. A configured camera whose device is
  // currently absent still shows (name + failed-preview placeholder), so the
  // user can tell it's expected but not detected.
  const { baseUrl, fetchWithHeaders } = useApi();
  const [serverCameras, setServerCameras] = useState<ServerCamera[] | null>(null);
  const [inventoryError, setInventoryError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    setServerCameras(null);
    setInventoryError("");
    void (async () => {
      try {
        const response = await fetchWithHeaders(`${baseUrl}/api/deploy/cameras`, { signal: controller.signal });
        if (!response.ok) throw new Error(`相机设备检查失败 (${response.status})`);
        const data = await response.json();
        if (!controller.signal.aborted && data.preview_backend === 'wsl') {
          setServerCameras(data.cameras.filter((camera: ServerCamera) => camera.role === 'head' || camera.role === 'wrist'));
        }
      } catch (error) {
        if (!controller.signal.aborted) setInventoryError(String(error));
      }
    })();
    return () => controller.abort();
  }, [baseUrl, fetchWithHeaders, reloadKey]);
  const configured = selectedRecord?.cameras ?? [];
  const feeds = serverCameras !== null ? serverCameras.map(c => ({
    key: c.deviceId, name: c.role!, deviceId: c.deviceId,
    rotation: c.capture?.rotation ?? 0,
    width: c.capture?.width ?? 640, height: c.capture?.height ?? 480,
  })) : configured.map((c) => ({
    key: c.id,
    name: c.name,
    deviceId: c.device_id,
    rotation: c.rotation,
    width: c.width,
    height: c.height,
  }));

  return (
    <div className="bg-gray-900 rounded-lg p-4 flex flex-col gap-4 h-full">
      <div className="flex items-center justify-between">
        <h2 className="text-xl font-medium text-gray-200">Cameras</h2>
        <div className="flex items-center gap-2">
          {enabled && (
            <Button
              type="button"
              variant="ghost"
              size="icon"
              onClick={() => setReloadKey((k) => k + 1)}
              className="h-9 w-9 text-gray-400 hover:text-white flex-shrink-0"
              title="Retry camera feeds (e.g. after reconnecting a camera)"
              aria-label="Retry camera feeds"
            >
              <RefreshCw className="w-4 h-4" />
            </Button>
          )}
          <Label htmlFor="teleop-camera-toggle" className="text-sm text-gray-400">
            {enabled ? "On" : "Off"}
          </Label>
          <Switch
            id="teleop-camera-toggle"
            checked={enabled}
            onCheckedChange={setEnabled}
          />
        </div>
      </div>

      {enabled && inventoryError && <p role="alert" className="text-sm text-red-300">{inventoryError}</p>}
      {enabled ? (
        feeds.length > 0 ? (
          <div className="flex flex-col gap-3 overflow-y-auto">
            {feeds.map((feed) => (
              <CameraFeed
                key={`${feed.key}:${reloadKey}`}
                deviceId={feed.deviceId}
                label={feed.name}
                rotation={feed.rotation}
                width={feed.width}
                height={feed.height}
              />
            ))}
          </div>
        ) : (
          <p className="text-sm text-gray-500">
            {serverCameras !== null ? "未找到公共配置中的 head/wrist 相机，请检查 USB 连接后重试。" : robotsLoading ? "Loading robot..." : "No cameras configured for this robot."}
          </p>
        )
      ) : (
        <p className="text-sm text-gray-500">
          Turn on to watch your cameras while you teleoperate.
        </p>
      )}
    </div>
  );
};

export default TeleopCameraPanel;
