import {spawn} from 'node:child_process';
import env from '@next/env';
env.loadEnvConfig(process.cwd(),false,{info(){},error(){}});
// Explicit test override; production settings and .env files remain untouched.
const child=spawn(process.execPath,['node_modules/next/dist/bin/next','dev','--hostname','127.0.0.1','--port','3101'],{
  windowsHide:true,stdio:'inherit',env:{...process.env,B0_STORE:'supabase',B0_MODEL_MODE:'live'},
});
child.on('exit',code=>{process.exitCode=code??1;});
