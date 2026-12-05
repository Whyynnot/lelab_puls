// @vitest-environment jsdom
import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, test, vi } from 'vitest';
import RobotConfigManager from './RobotConfigManager';
import type { RobotRecord } from '@/hooks/useRobots';
const mocks = vi.hoisted(() => ({ fetcher: vi.fn(), navigate: vi.fn(), toast: vi.fn() }));
vi.mock('@/contexts/ApiContext', () => ({ useApi: () => ({ baseUrl: '', fetchWithHeaders: mocks.fetcher }) }));
vi.mock('@/hooks/use-toast', () => ({ useToast: () => ({ toast: mocks.toast }) }));
vi.mock('react-router-dom', () => ({ useNavigate: () => mocks.navigate }));
vi.mock('./RobotTile', () => ({ default: ({ robot, onTeleop }: any) => <button onClick={() => onTeleop(robot)}>start</button> }));
for (const valid of [true, false]) test(`refreshes stale ports before starting; valid=${valid}`, async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  const robot = { name: 'SO101', leader_port: '/dev/ttyACM0', follower_port: '/dev/ttyACM1', leader_config: 'leader', follower_config: 'follower', is_clean: true } as RobotRecord;
  mocks.fetcher.mockReset().mockResolvedValueOnce({ ok: valid, json: async () => ({ robot: valid ? { ...robot, leader_port: '/dev/ttyACM1', follower_port: '/dev/ttyACM0' } : null }) }).mockResolvedValue({ ok: true, json: async () => ({ success: true }) });
  const container = document.createElement('div'), root = createRoot(container);
  try {
    await act(async () => root.render(<RobotConfigManager selectedName="SO101" selectedRecord={robot} availableNames={['SO101']} isLoading={false} selectRobot={vi.fn()} createRobot={vi.fn()} deleteRobot={vi.fn()} />));
    await act(async () => container.querySelector('button')!.click());
    if (valid) {
      expect(JSON.parse(mocks.fetcher.mock.calls[1][1].body)).toMatchObject({ leader_port: '/dev/ttyACM1', follower_port: '/dev/ttyACM0' });
    } else expect(mocks.fetcher).toHaveBeenCalledTimes(1);
  } finally { act(() => root.unmount()); }
});
